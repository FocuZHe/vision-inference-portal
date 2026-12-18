import shutil
import subprocess
from pathlib import Path

import pytest

from portal.quality_preview import preview_demo, verify_mp4


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe are required")
def test_quality_preview_uses_a_playable_mp4_and_rejects_invalid_media(tmp_path):
    sample = tmp_path / "smoke.avi"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25",
                    "-t", "10", "-c:v", "mpeg4", str(sample)], check=True)
    mp4 = preview_demo(sample)
    assert mp4.index(b"moov") < mp4.index(b"mdat")
    assert verify_mp4(mp4) == {"duration": 10.0, "width": 640, "height": 360, "fps": 25.0}
    with pytest.raises(ValueError):
        verify_mp4(b"\0\0\0\x18ftypisom")
