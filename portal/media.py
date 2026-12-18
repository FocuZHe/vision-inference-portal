from __future__ import annotations

import json
import subprocess
from pathlib import Path

from portal.storage import MAX_UPLOAD_BYTES, check_cache


CFR = 25
FRAME_STRIDE = 5
MAX_SECONDS = 30
MAX_FRAMES = 150
VIDEO_DEMUXERS = "mov,avi,mpegts,matroska,webm,hevc,h264,mpegvideo,mpeg,flv"


def _probe(path: Path, *, restricted: bool) -> dict:
    demuxers = ["-format_whitelist", VIDEO_DEMUXERS] if restricted else []
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", *demuxers,
         "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,codec_type,duration:format=duration",
         "-of", "json", "-i", str(path)],
        capture_output=True, check=True, timeout=15,
    )
    return json.loads(completed.stdout)


def normalize_video(source: Path, output: Path, root: Path) -> dict:
    if source.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("video exceeds 50 MiB")
    check_cache(root, 64 * 1024**2)
    try:
        video = _probe(source, restricted=True)
        stream = video["streams"][0]
        duration = float(stream.get("duration") or video["format"]["duration"])
        width, height = stream["width"], stream["height"]
    except (ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as error:
        raise ValueError("video container, duration or dimensions could not be verified") from error
    if not 0 < duration <= MAX_SECONDS + 0.001:
        raise ValueError("video must be 30 seconds or shorter")
    if not 0 < width <= 4096 or not 0 < height <= 4096 or width * height > 4096 * 2160:
        raise ValueError("video resolution exceeds the 4K decoding budget")
    output.parent.mkdir(exist_ok=True, parents=True)
    try:
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
             "-protocol_whitelist", "file,pipe", "-format_whitelist", VIDEO_DEMUXERS,
             "-threads", "2", "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
             "-filter_threads", "1", "-vf",
             f"fps={CFR},pad=ceil(iw/2)*2:ceil(ih/2)*2,setpts=PTS-STARTPTS,scale=in_range=auto:out_range=tv,format=yuv420p",
             "-t", str(MAX_SECONDS), "-fps_mode", "cfr", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-color_range", "tv", "-g", str(CFR), "-movflags", "+faststart", "-threads", "2", "-preset", "veryfast",
             "-fs", str(64 * 1024**2), str(output)],
            capture_output=True, check=True, timeout=180,
        )
        normalized = _probe(output, restricted=False)["streams"][0]
        frame_count = int(normalized["nb_frames"])
        expected_size = ("h264", "yuv420p", f"{CFR}/1")
        actual_size = (normalized["codec_name"], normalized["pix_fmt"], normalized["avg_frame_rate"])
        if actual_size != expected_size or not 0 < frame_count <= MAX_SECONDS * CFR:
            raise ValueError("normalized video failed the H.264/CFR contract")
        if abs(frame_count / CFR - duration) > 2 / CFR:
            raise ValueError("normalized video is incomplete")
        return {"width": normalized["width"], "height": normalized["height"], "frame_count": frame_count, "fps": CFR}
    except (ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
        output.unlink(missing_ok=True)
        raise ValueError("video could not be normalized within job limits") from error
