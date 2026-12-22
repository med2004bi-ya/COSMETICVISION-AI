"""FFmpeg helpers for browser-compatible annotated videos.

OpenCV writes a temporary MPEG-4 Part 2 (``mp4v``) file. That codec is not
decoded by Chrome/Edge/Firefox, so the file is converted with FFmpeg to H.264
(``libx264``) with ``yuv420p`` pixels in an MP4 container using ``+faststart``.
The result plays inline and supports HTTP Range seeking.

Only a validated H.264 / yuv420p file with a non-zero size and a positive
duration is ever published as the final annotated video. When FFmpeg is missing
or the conversion fails, a typed :class:`FFmpegError` is raised and no final
file is written.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

#: Codec and pixel format required for inline browser playback.
H264_CODEC = "h264"
BROWSER_PIX_FMT = "yuv420p"

#: Default timeout for one conversion (seconds).
FFMPEG_TIMEOUT_SECONDS = 600.0

#: Maximum number of FFmpeg stderr characters kept in an error message.
MAX_STDERR_CHARS = 600

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_WIDTH_HEIGHT_RE = re.compile(r"\b(\d{2,5})x(\d{2,5})\b")


class FFmpegError(Exception):
    """Typed error raised when FFmpeg is unavailable or a conversion fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ffmpeg_error",
        details: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details


@dataclass(frozen=True)
class VideoInfo:
    """Video stream metadata read by FFmpeg/ffprobe."""

    codec: str
    pix_fmt: str | None
    duration_seconds: float
    width: int | None = None
    height: int | None = None
    size_bytes: int = 0

    @property
    def is_browser_compatible(self) -> bool:
        return (
            self.codec.lower() == H264_CODEC
            and (self.pix_fmt or "").lower() == BROWSER_PIX_FMT
            and self.duration_seconds > 0
            and self.size_bytes > 0
        )


# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------
def _resolve_executable(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip().strip('"')
    if not text:
        return None
    candidate = Path(text).expanduser()
    if candidate.is_file():
        return str(candidate)
    return shutil.which(text)


def find_ffmpeg(preferred: str | None = None) -> str | None:
    """Locate an FFmpeg executable.

    Order: explicit ``preferred`` value, ``FFMPEG_BINARY`` environment variable,
    ``ffmpeg`` on PATH, then the binary bundled with ``imageio-ffmpeg`` (listed
    in ``requirements.txt`` so no system FFmpeg installation is required).
    Returns ``None`` when no executable can be found.
    """
    for value in (preferred, os.environ.get("FFMPEG_BINARY"), "ffmpeg"):
        resolved = _resolve_executable(value)
        if resolved:
            return resolved
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - optional dependency fallback
        bundled = None
    return _resolve_executable(bundled)


def find_ffprobe(ffmpeg: str | None = None) -> str | None:
    """Locate ffprobe (PATH, ``FFPROBE_BINARY`` or next to FFmpeg)."""
    for value in (os.environ.get("FFPROBE_BINARY"), "ffprobe"):
        resolved = _resolve_executable(value)
        if resolved:
            return resolved
    if ffmpeg:
        ffmpeg_path = Path(ffmpeg)
        for name in ("ffprobe.exe", "ffprobe"):
            sibling = ffmpeg_path.with_name(name)
            if sibling.is_file():
                return str(sibling)
    return None


# ---------------------------------------------------------------------------
# Subprocess helper
# ---------------------------------------------------------------------------
def _run(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=creationflags,
    )


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------
def _probe_with_ffprobe(ffprobe: str, path: Path) -> VideoInfo:
    result = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        timeout=30.0,
    )
    if result.returncode != 0:
        raise FFmpegError(
            f"ffprobe could not read '{path.name}'.",
            code="video_probe_failed",
            details=(result.stderr or "").strip()[-MAX_STDERR_CHARS:] or None,
        )
    try:
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams") or []
        if not streams:
            raise ValueError("no video stream")
        stream = streams[0]
        codec = str(stream.get("codec_name") or "").lower()
        pix_fmt = stream.get("pix_fmt")
        duration_raw = stream.get("duration") or (payload.get("format") or {}).get("duration")
        duration = float(duration_raw) if duration_raw is not None else 0.0
        width = int(stream["width"]) if stream.get("width") is not None else None
        height = int(stream["height"]) if stream.get("height") is not None else None
    except (ValueError, TypeError, KeyError) as exc:
        raise FFmpegError(
            f"Could not parse ffprobe output for '{path.name}'.",
            code="video_probe_failed",
        ) from exc
    if not codec:
        raise FFmpegError(
            f"No video codec reported for '{path.name}'.",
            code="video_probe_failed",
        )
    return VideoInfo(
        codec=codec,
        pix_fmt=str(pix_fmt) if pix_fmt else None,
        duration_seconds=duration,
        width=width,
        height=height,
        size_bytes=path.stat().st_size,
    )


def _parse_ffmpeg_report(text: str, path: Path) -> VideoInfo:
    video_line = next((line for line in text.splitlines() if "Video:" in line), None)
    if video_line is None:
        raise FFmpegError(
            f"No video stream found in '{path.name}'.",
            code="video_probe_failed",
            details=text.strip()[-MAX_STDERR_CHARS:] or None,
        )
    codec_match = re.search(r"Video:\s*([A-Za-z0-9_]+)", video_line)
    if codec_match is None:
        raise FFmpegError(
            f"Could not read the video codec of '{path.name}'.",
            code="video_probe_failed",
        )
    codec = codec_match.group(1).lower()

    pix_fmt: str | None = None
    for segment in video_line.split(",")[1:]:
        token = segment.strip().split("(")[0].strip().split(" ")[0]
        if token and re.fullmatch(r"[a-z0-9_]+", token):
            pix_fmt = token
            break

    duration_match = _DURATION_RE.search(text)
    duration = 0.0
    if duration_match:
        hours, minutes, seconds = duration_match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    size_match = None
    for match in _WIDTH_HEIGHT_RE.finditer(video_line):
        size_match = match
    width = int(size_match.group(1)) if size_match else None
    height = int(size_match.group(2)) if size_match else None

    return VideoInfo(
        codec=codec,
        pix_fmt=pix_fmt,
        duration_seconds=duration,
        width=width,
        height=height,
        size_bytes=path.stat().st_size,
    )


def probe_video(path: str | Path, *, ffmpeg: str | None = None) -> VideoInfo:
    """Read codec, pixel format and duration of a video file.

    Uses ffprobe when available and falls back to parsing FFmpeg's stream
    report (the two come from the same FFmpeg libraries).
    """
    video_path = Path(path)
    if not video_path.is_file():
        raise FFmpegError(
            f"Video file not found: '{video_path.name}'.", code="video_missing"
        )
    if video_path.stat().st_size <= 0:
        raise FFmpegError(
            f"Video file is empty: '{video_path.name}'.", code="video_missing"
        )
    binary = ffmpeg or find_ffmpeg()
    if binary is None:
        raise FFmpegError(
            "FFmpeg is not available: install it or the imageio-ffmpeg package.",
            code="ffmpeg_unavailable",
        )

    ffprobe = find_ffprobe(binary)
    if ffprobe:
        try:
            return _probe_with_ffprobe(ffprobe, video_path)
        except FFmpegError:
            pass
    result = _run([binary, "-hide_banner", "-i", str(video_path)], timeout=30.0)
    text = (result.stderr or "") + "\n" + (result.stdout or "")
    return _parse_ffmpeg_report(text, video_path)


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def transcode_to_h264(
    src: str | Path,
    dst: str | Path,
    *,
    ffmpeg: str | None = None,
    timeout: float = FFMPEG_TIMEOUT_SECONDS,
    crf: int = 20,
    preset: str = "veryfast",
) -> VideoInfo:
    """Convert ``src`` to a browser-compatible H.264 MP4 at ``dst``.

    The output is written to a temporary file next to ``dst``, validated
    (codec h264, pixel format yuv420p, positive duration, non-zero size), then
    atomically moved to ``dst``. ``src`` and ``dst`` may be the same path for
    an in-place migration. On any failure the temporary file is removed and
    ``dst`` is left untouched.
    """
    source = Path(src)
    destination = Path(dst)
    if not source.is_file() or source.stat().st_size <= 0:
        raise FFmpegError(
            f"Source video not found or empty: '{source.name}'.", code="video_missing"
        )
    binary = ffmpeg or find_ffmpeg()
    if binary is None:
        raise FFmpegError(
            "FFmpeg is not available: install it or the imageio-ffmpeg package.",
            code="ffmpeg_unavailable",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f"{destination.stem}.tmp{destination.suffix or '.mp4'}")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass

    command = [
        binary,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        # yuv420p requires even dimensions; this is a no-op for even inputs.
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-pix_fmt",
        BROWSER_PIX_FMT,
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(tmp),
    ]
    try:
        result = _run(command, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise FFmpegError(
            f"FFmpeg conversion timed out after {timeout:.0f} seconds.",
            code="video_transcode_failed",
        ) from exc
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise FFmpegError(
            f"Could not start FFmpeg: {exc}", code="video_transcode_failed"
        ) from exc

    if result.returncode != 0:
        details = (result.stderr or "").strip()[-MAX_STDERR_CHARS:]
        tmp.unlink(missing_ok=True)
        message = f"FFmpeg could not convert '{source.name}' to H.264"
        if details:
            message = f"{message}: {details}"
        raise FFmpegError(
            message, code="video_transcode_failed", details=details or None
        )

    try:
        if not tmp.is_file() or tmp.stat().st_size <= 0:
            raise FFmpegError(
                f"FFmpeg produced no output for '{source.name}'.",
                code="video_transcode_failed",
            )
        info = probe_video(tmp, ffmpeg=binary)
        if not info.is_browser_compatible:
            raise FFmpegError(
                "Converted video is not browser compatible "
                f"(codec={info.codec}, pix_fmt={info.pix_fmt}, "
                f"duration={info.duration_seconds:.2f}s).",
                code="video_validation_failed",
            )
        tmp.replace(destination)
        return VideoInfo(
            codec=info.codec,
            pix_fmt=info.pix_fmt,
            duration_seconds=info.duration_seconds,
            width=info.width,
            height=info.height,
            size_bytes=destination.stat().st_size,
        )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
