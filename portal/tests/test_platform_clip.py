import json
import shutil
import subprocess
from pathlib import Path

import pytest

from portal.platform_clip import encode_clip


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe are required")
def test_clip_is_seekable_browser_mp4_with_one_second_per_source_frame(tmp_path):
    import cv2
    import numpy as np
    frames = [cv2.imencode(".jpg", np.full((360, 640, 3), level, np.uint8))[1].tobytes()
              for level in (20, 160)]
    clip = encode_clip(frames)
    assert clip.index(b"moov") < clip.index(b"mdat")
    path = tmp_path / "clip.mp4"
    path.write_bytes(clip)
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt,avg_frame_rate,duration,nb_frames",
         "-of", "json", str(path)], capture_output=True, check=True,
    )
    assert json.loads(result.stdout)["streams"] == [
        {"codec_name": "h264", "pix_fmt": "yuv420p", "avg_frame_rate": "25/1", "duration": "2.000000", "nb_frames": "50"}
    ]
