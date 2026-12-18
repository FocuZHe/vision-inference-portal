import json
from datetime import UTC, date, datetime

from portal.platform_archive import PlatformArchive


def test_archive_keeps_index_rows_without_evidence_and_handles_incomplete_append(tmp_path):
    indexes = tmp_path / "index"
    evidence = tmp_path / "evidence"
    indexes.mkdir()
    evidence.mkdir()
    first, second = "a" * 64, "b" * 64
    path = indexes / "test-vis-1.jsonl"

    def row(sequence, digest):
        return json.dumps({
            "format": "ads.v2.raw-video/1", "encoding": "jpeg", "cameraId": path.stem, "sha256": digest,
            "rawRef": f"sha256:{digest}", "receivedAtUs": 1795772294000000 + 1000 * sequence,
            "streamEpoch": 1, "sequence": sequence, "width": 1920, "height": 1080,
        }).encode()

    path.write_bytes(row(1, first) + b"\n" + row(2, second))
    archive = PlatformArchive(indexes, evidence)
    assert archive.page(None, None, False, 1, 24)["total"] == 1
    assert archive.page(None, None, True, 1, 24)["total"] == 0
    with path.open("ab") as stream:
        stream.write(b"\n")
    (evidence / f"{second}.bin").touch()
    archive.refreshed_at = float("-inf")
    page = archive.page(None, date(2026, 11, 27), False, 1, 1)
    assert page["total"] == 2 and page["rows"][0]["id"] == second and page["rows"][0]["has_media"]
    assert archive.page(None, None, False, 2, 1)["rows"][0]["id"] == first
    assert archive.indexed(first) and archive.indexed(second)
    seek = datetime.fromtimestamp(1795772294001000 / 1_000_000, UTC)
    located = archive.page(None, None, False, 1, 1, seek)
    assert located["page"] == 2 and located["selected_offset"] == 0
    assert located["coverage"]["log_from"] == seek.isoformat()
    assert located["coverage"]["media_from"] == page["rows"][0]["captured_at"]
