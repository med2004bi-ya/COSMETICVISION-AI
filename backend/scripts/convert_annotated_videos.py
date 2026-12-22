"""Convert existing annotated videos to browser-compatible H.264 MP4.

Videos generated before the FFmpeg conversion was added are MPEG-4 Part 2
(``mp4v``), which Chrome/Edge/Firefox cannot play inline. This script finds
``STORAGE_DIR/outputs/batch_*/annotated.mp4`` files, probes them and converts
the incompatible ones in place to H.264 / yuv420p / +faststart.

Usage (from ``backend/``):

    python scripts/convert_annotated_videos.py --dry-run
    python scripts/convert_annotated_videos.py

The conversion is atomic: a temporary file is validated first and only then
replaces the original. On failure the original file is left untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as ``python scripts/convert_annotated_videos.py`` from backend/.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.services.video_transcoder import (
    FFmpegError,
    find_ffmpeg,
    probe_video,
    transcode_to_h264,
)


def _format_info(info) -> str:
    return (
        f"{info.codec}/{info.pix_fmt or '?'}, "
        f"{info.duration_seconds:.2f}s, {info.size_bytes} bytes"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert annotated mp4v videos to browser-compatible H.264 MP4."
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="Storage directory to scan (default: STORAGE_DIR from settings).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be converted without modifying any file.",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    if args.storage_dir is not None:
        settings.storage_dir = args.storage_dir
    storage = settings.storage_path
    outputs = storage / "outputs"

    ffmpeg = find_ffmpeg(settings.ffmpeg_binary)
    if ffmpeg is None:
        print(
            "ERROR: FFmpeg is not available. Install FFmpeg or the "
            "imageio-ffmpeg package (see requirements.txt).",
            file=sys.stderr,
        )
        return 2

    videos = sorted(outputs.glob("batch_*/annotated.mp4"))
    if not videos:
        print(f"No annotated videos found under {outputs}.")
        return 0

    print(f"FFmpeg: {ffmpeg}")
    print(f"Scanning {len(videos)} annotated video(s) under {outputs}.")
    converted = 0
    skipped = 0
    failures = 0

    for path in videos:
        try:
            info = probe_video(path, ffmpeg=ffmpeg)
        except FFmpegError as exc:
            print(f"[ERROR] {path}: {exc.message}", file=sys.stderr)
            failures += 1
            continue

        if info.is_browser_compatible:
            print(f"[SKIP] {path} already {_format_info(info)}")
            skipped += 1
            continue

        print(f"[CONVERT] {path} ({_format_info(info)})")
        if args.dry_run:
            continue
        try:
            new_info = transcode_to_h264(path, path, ffmpeg=ffmpeg)
        except FFmpegError as exc:
            print(f"[ERROR] {path}: {exc.message}", file=sys.stderr)
            failures += 1
            continue
        print(f"[OK] {path} -> {_format_info(new_info)}")
        converted += 1

    print(
        f"Done: converted={converted}, already_compatible={skipped}, "
        f"failures={failures}, dry_run={args.dry_run}."
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
