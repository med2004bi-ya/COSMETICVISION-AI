"""Generate the deterministic sample conveyor video used to verify Phase 3.

Creates a short 960x540 video in which four real bottle photos (two amber pump
bottles and two black trigger-spray bottles, see samples/README.md for
attribution) move left-to-right on a synthetic dark conveyor belt, crossing a
central inspection zone. Focus blur increases towards the frame edges so the
best-crop selector has a meaningful sharpness gradient to work with.

Usage (from the backend/ directory):
    python scripts/generate_sample_video.py
    python scripts/generate_sample_video.py --output samples/sample_conveyor.mp4

H.264 output uses imageio-ffmpeg when available; otherwise it falls back to
OpenCV's built-in ``mp4v`` encoder.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BACKEND_DIR / "samples"
DEFAULT_SOURCE_DIR = SAMPLES_DIR / "source"
DEFAULT_OUTPUT = SAMPLES_DIR / "sample_conveyor.mp4"

WIDTH, HEIGHT = 960, 540
FPS = 15.0
FRAME_COUNT = 160
BOTTLE_HEIGHT = 370
BOTTLE_TOP = 78
SPEED_PX_PER_SECOND = 170.0
BOTTLE_SPACING = 190.0
FIRST_START_X = -90.0
SEQUENCE = ("amber_pump.jpg", "spray_bottle.jpg", "amber_pump.jpg", "spray_bottle.jpg")
SOURCE_NAMES = {"amber_pump.jpg": "amber_pump.jpg", "spray_bottle.jpg": "spray_bottle.jpg"}


# --------------------------------------------------------------------------
# Source image cut-out (near-white studio backgrounds -> transparent)
# --------------------------------------------------------------------------
def cutout_bottle(path: Path, target_height: int) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read source image: {path}")
    h, w = image.shape[:2]
    near_white = np.all(image >= 235, axis=2).astype(np.uint8)
    count, labels = cv2.connectedComponents(near_white, connectivity=4)
    border_labels: set[int] = set(labels[0, :].tolist())
    border_labels.update(labels[-1, :].tolist())
    border_labels.update(labels[:, 0].tolist())
    border_labels.update(labels[:, -1].tolist())
    border_labels.discard(0)
    background = np.isin(labels, list(border_labels)) if border_labels else np.zeros((h, w), bool)
    alpha = np.where(background, 0, 255).astype(np.uint8)
    alpha = cv2.medianBlur(alpha, 5)

    ys, xs = np.where(alpha > 128)
    if len(xs) == 0:
        raise SystemExit(f"No foreground found in source image: {path}")
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop = image[y1:y2, x1:x2]
    alpha_crop = alpha[y1:y2, x1:x2]

    scale = target_height / crop.shape[0]
    new_w = max(1, int(round(crop.shape[1] * scale)))
    crop = cv2.resize(crop, (new_w, target_height), interpolation=cv2.INTER_AREA)
    alpha_crop = cv2.resize(alpha_crop, (new_w, target_height), interpolation=cv2.INTER_AREA)
    return crop, alpha_crop


def apply_focus_blur(
    crop: np.ndarray, alpha: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Blur bottle + alpha mask together (premultiplied-safe: blur channels and mask)."""
    if sigma <= 0.05:
        return crop, alpha
    ksize = max(3, int(round(sigma * 4)) | 1)
    blurred_crop = cv2.GaussianBlur(crop, (ksize, ksize), sigmaX=sigma)
    blurred_alpha = cv2.GaussianBlur(alpha, (ksize, ksize), sigmaX=sigma)
    return blurred_crop, blurred_alpha


def paste_rgba(
    frame: np.ndarray, crop: np.ndarray, alpha: np.ndarray, left: int, top: int
) -> None:
    h, w = crop.shape[:2]
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(fw, left + w), min(fh, top + h)
    if x1 >= x2 or y1 >= y2:
        return
    cx1, cy1 = x1 - left, y1 - top
    cx2, cy2 = cx1 + (x2 - x1), cy1 + (y2 - y1)
    a = (alpha[cy1:cy2, cx1:cx2].astype(np.float32) / 255.0)[..., None]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    blended = crop[cy1:cy2, cx1:cx2].astype(np.float32) * a + roi * (1.0 - a)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Synthetic conveyor background
# --------------------------------------------------------------------------
def build_background(frame_index: int) -> np.ndarray:
    top_color = np.array([92, 94, 96], np.float32)
    bottom_color = np.array([56, 58, 60], np.float32)
    ramp = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None, None]
    column = (top_color * (1.0 - ramp) + bottom_color * ramp).astype(np.uint8)
    background = np.repeat(column, WIDTH, axis=1)

    # Moving diagonal belt slats (same direction as bottles).
    product = (frame_index / FPS) * SPEED_PX_PER_SECOND
    offset = int(round(product)) % 64
    for x in range(-HEIGHT + offset, WIDTH + HEIGHT, 64):
        cv2.line(background, (x, 44), (x - 56, HEIGHT - 48), (74, 76, 78), 2)

    # Rails.
    cv2.rectangle(background, (0, 0), (WIDTH, 38), (108, 110, 113), -1)
    cv2.rectangle(background, (0, 38), (WIDTH, 44), (38, 40, 42), -1)
    cv2.rectangle(background, (0, HEIGHT - 44), (WIDTH, HEIGHT), (108, 110, 113), -1)
    cv2.rectangle(background, (0, HEIGHT - 50), (WIDTH, HEIGHT - 40), (38, 40, 42), -1)
    return background


def focus_sigma_for_x(cx: float) -> float:
    """Sharp near the frame centre (inspection zone), progressively blurrier at edges."""
    distance = abs(cx - WIDTH * 0.5) / (WIDTH * 0.5)  # 0 at centre .. 1 at edge
    t = max(0.0, (distance - 0.12) / 0.88)
    return float((t**1.6) * 2.2)


def render_frames(source_dir: Path):
    cutouts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in set(SEQUENCE):
        cutouts[name] = cutout_bottle(source_dir / name, BOTTLE_HEIGHT)

    for frame_index in range(FRAME_COUNT):
        t = frame_index / FPS
        frame = build_background(frame_index)
        for index, name in enumerate(SEQUENCE):
            cx = FIRST_START_X + SPEED_PX_PER_SECOND * t - index * BOTTLE_SPACING
            crop, alpha = cutouts[name]
            w = crop.shape[1]
            if cx + w / 2 < -5 or cx - w / 2 > WIDTH + 5:
                continue
            left = int(round(cx - w / 2))
            blurred_crop, blurred_alpha = apply_focus_blur(crop, alpha, focus_sigma_for_x(cx))
            paste_rgba(frame, blurred_crop, blurred_alpha, left, BOTTLE_TOP)
        yield frame


def encode_video(frames, output: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio_ffmpeg
    except ImportError:
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (WIDTH, HEIGHT),
        )
        if not writer.isOpened():
            raise SystemExit("Could not open OpenCV VideoWriter (mp4v).")
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        return "mp4v (OpenCV)"

    generator = imageio_ffmpeg.write_frames(
        str(output),
        size=(WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=None,
        output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"],
        ffmpeg_log_level="error",
    )
    generator.send(None)
    try:
        for frame in frames:
            generator.send(frame)
    finally:
        generator.close()
    return "libx264 / yuv420p (imageio-ffmpeg)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    codec = encode_video(render_frames(args.source_dir), args.output)
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Wrote {args.output} ({size_kb:.1f} KiB, {FRAME_COUNT} frames @ {FPS:g} fps, {codec})")


if __name__ == "__main__":
    main()
