from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from pydantic import BaseModel, Field


CLIP_SOURCE_FPS = 1
MAX_CLIP_INPUT = 32 * 1024**2
MAX_CLIP_OUTPUT = 16 * 1024**2


class ClipRequest(BaseModel):
    frames: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(min_length=2, max_length=24)


def encode_clip(jpegs: list[bytes]) -> bytes:
    """Create a seekable MP4 from the selected JPEGs in the supplied order."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise FileNotFoundError("FFmpeg is unavailable")
    with TemporaryDirectory(prefix="portal-clip-") as directory:
        output = Path(directory) / "preview.mp4"
        subprocess.run(
            [binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-protocol_whitelist", "pipe",
             "-f", "image2pipe", "-framerate", str(CLIP_SOURCE_FPS), "-c:v", "mjpeg", "-threads", "1",
             "-i", "pipe:0", "-map", "0:v:0", "-an", "-filter_threads", "1",
             "-vf", "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2:out_range=tv,"
             "pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-color_range", "tv", "-g", "25",
             "-threads", "1", "-movflags", "+faststart", "-fs", str(MAX_CLIP_OUTPUT), str(output)],
            input=b"".join(jpegs), capture_output=True, check=True, timeout=25,
        )
        if not 0 < output.stat().st_size < MAX_CLIP_OUTPUT:
            raise ValueError("generated MP4 exceeds its size limit")
        return output.read_bytes()
