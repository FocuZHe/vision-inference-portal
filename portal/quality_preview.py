from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException, Request


MAX_QUALITY_VIDEO = 16 * 1024**2
MAX_SECONDS = 30


async def read_mp4(request: Request) -> bytes:
    if request.headers.get("content-type", "").split(";", 1)[0] != "video/mp4":
        raise HTTPException(415, "请提交 MP4 视频。")
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_QUALITY_VIDEO:
            raise HTTPException(413, "视频超出 16 MiB。")
        content.extend(chunk)
    if len(content) < 12 or content[4:8] != b"ftyp":
        raise HTTPException(422, "无法识别 MP4 视频文件。")
    return bytes(content)


def verify_mp4(data: bytes) -> dict:
    try:
        with TemporaryDirectory(prefix="portal-quality-") as directory:
            path = Path(directory) / "input.mp4"
            path.write_bytes(data)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", "mov",
                 "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,codec_name,avg_frame_rate:format=duration",
                 "-of", "json", str(path)], capture_output=True, check=True, timeout=10,
            )
        payload = json.loads(probe.stdout)
        video = payload["streams"][0]
        numerator, denominator = map(int, video["avg_frame_rate"].split("/"))
        fps = numerator / denominator
        width, height = video["width"], video["height"]
        duration = float(payload["format"]["duration"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as error:
        raise ValueError("无法解析视频时长、画面或帧率。") from error
    if (video["codec_name"] != "h264" or not 0 < duration <= MAX_SECONDS
            or not 0 < fps <= 60 or not 0 < width <= 1920 or not 0 < height <= 1920 or width * height > 1920 * 1080):
        raise ValueError("请使用 30 秒以内、1080p 以内、60 FPS 以内的 H.264 MP4。")
    return {"duration": duration, "width": width, "height": height, "fps": fps}


def preview_demo(source: Path) -> bytes:
    with TemporaryDirectory(prefix="portal-quality-demo-") as directory:
        output = Path(directory) / "demo.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-protocol_whitelist", "file",
             "-format_whitelist", "avi", "-threads", "1", "-i", str(source), "-map", "0:v:0", "-an",
             "-t", "12", "-filter_threads", "1", "-vf", "fps=25,format=yuv420p",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", "25", "-threads", "1",
             "-movflags", "+faststart", str(output)],
            capture_output=True, check=True, timeout=12,
        )
        if not 0 < output.stat().st_size <= MAX_QUALITY_VIDEO:
            raise ValueError("sample MP4 exceeds the size limit")
        return output.read_bytes()
