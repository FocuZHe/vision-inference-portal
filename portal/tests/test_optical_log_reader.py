import json

from portal.optical_log_reader import ReceiverIndex


def test_optical_archive_filters_the_transport_and_keeps_partial_appends(tmp_path):
    source = tmp_path / "index-20261128.jsonl"
    base = {"format": "ads.v2.raw-capture/1", "channel": "optical", "capturedAt": "2026-11-28T23:59:00+00:00",
            "messageId": "03010001", "sequence": 1, "session": 2**53 + 3, "length": 343, "opaque_sample": "ignored"}
    data = lambda row: json.dumps(row).encode()
    source.write_bytes(data(base) + b"\n" + data({**base, "channel": "radio"}) + b"\n"
                       + data({**base, "messageId": "03050002", "sequence": 2}))
    index = ReceiverIndex(tmp_path)
    result = index.page({"day": "2026-11-29"})
    assert result["all_records"] == result["total"] == 1
    assert result["rows"][0]["session"] == str(2**53 + 3)
    assert "opaque_sample" not in result["rows"][0]
    with source.open("ab") as stream:
        stream.write(b"\n")
    index.refreshed_at = float("-inf")
    result = index.page({"code": "03050002"})
    assert len(result["rows"]) == 1 and result["total"] == 1 and result["all_records"] == 2
