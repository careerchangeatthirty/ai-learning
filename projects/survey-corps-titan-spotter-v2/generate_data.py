#!/usr/bin/env python3
"""Generate synthetic wall-and-Titan images for Titan Spotter v2.

Supports `--hard` mode adding color jitter and random occlusion so you can
ablate whether your classifier relies on simple color shortcuts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.viz import draw_boxes, overlay_mask, save_image  # noqa: E402

CLASS_NAMES = ("pure", "abnormal", "colossal")
PURE_COLOR = (220, 170, 110)
ABNORMAL_COLOR = (70, 190, 90)
COLOSSAL_COLOR = (190, 55, 45)
SKY_COLOR = (90, 150, 210)
WALL_COLOR = (130, 130, 140)
GROUND_COLOR = (70, 85, 70)
TITAN_COLORS = (PURE_COLOR, ABNORMAL_COLOR, COLOSSAL_COLOR)

CLASSIFY_SIZE = 64
DETECT_H = 480
DETECT_W = 640
SEED = 20261108


def _as_uint8_color(color):
    return np.asarray(color, dtype=np.uint8)


def _apply_hard_mode(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add mild RGB jitter and a small random occlusion patch."""
    jitter = rng.integers(-25, 26, size=image.shape, dtype=np.int16)
    out = np.clip(image.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
    h, w = out.shape[:2]
    oh, ow = int(rng.integers(h // 10, h // 4)), int(rng.integers(w // 10, w // 4))
    y = int(rng.integers(0, max(1, h - oh)))
    x = int(rng.integers(0, max(1, w - ow)))
    out[y:y + oh, x:x + ow] = np.array([100, 100, 105], dtype=np.uint8)
    return out


def _fill_sky_wall(height, width, wall_top, wall_bot):
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = _as_uint8_color(SKY_COLOR)
    image[wall_top:wall_bot] = _as_uint8_color(WALL_COLOR)
    if wall_bot < height:
        image[wall_bot:] = _as_uint8_color(GROUND_COLOR)
    return image


def _paint_titan(image, box, color):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = image.shape[:2]
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 > x1 and y2 > y1:
        image[y1:y2, x1:x2] = _as_uint8_color(color)
    return (x1, y1, x2, y2)


def make_classify_example(rng, class_id, size=CLASSIFY_SIZE, hard_mode=False):
    wall_top, wall_bot = int(size * 0.55), int(size * 0.84)
    image = _fill_sky_wall(size, size, wall_top, wall_bot)
    if class_id == 2:
        tw, th = int(rng.integers(26, 34)), int(rng.integers(36, 48))
    elif class_id == 1:
        tw, th = int(rng.integers(16, 24)), int(rng.integers(22, 32))
    else:
        tw, th = int(rng.integers(14, 22)), int(rng.integers(20, 30))
    x1 = int(rng.integers(2, max(3, size - tw - 2)))
    feet = int(rng.integers(wall_top + 4, min(size - 2, wall_bot + 4)))
    y2 = min(size - 1, max(th + 2, feet))
    y1 = max(1, y2 - th)
    box = _paint_titan(image, (x1, y1, x1 + tw, y2), TITAN_COLORS[class_id])
    if hard_mode:
        image = _apply_hard_mode(image, rng)
    return image, box


def make_segment_example(rng, size=CLASSIFY_SIZE, hard_mode=False):
    class_id = int(rng.integers(0, 3))
    image, box = make_classify_example(rng, class_id, size=size, hard_mode=hard_mode)
    wall_top, wall_bot = int(size * 0.55), int(size * 0.84)
    mask = np.zeros((size, size), dtype=np.int32)
    mask[wall_top:wall_bot] = 1
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = 2
    return image, mask


def make_demo_scene():
    height, width = DETECT_H, DETECT_W
    wall_top, wall_bot = 270, 410
    image = _fill_sky_wall(height, width, wall_top, wall_bot)
    planned = [
        ((80, 40, 240, 180), 0),
        ((320, 120, 480, 360), 1),
        ((500, 220, 600, 400), 2),
        ((30, 250, 130, 420), 0),
    ]
    boxes, class_ids = [], []
    mask = np.zeros((height, width), dtype=np.int32)
    mask[wall_top:wall_bot] = 1
    for box, cid in planned:
        painted = _paint_titan(image, box, TITAN_COLORS[cid])
        boxes.append(painted)
        class_ids.append(cid)
        x1, y1, x2, y2 = painted
        mask[y1:y2, x1:x2] = 2
    return image, np.asarray(boxes, dtype=np.float64), np.asarray(class_ids, dtype=np.int32), mask


def generate(root=None, seed=SEED, hard_mode=False):
    root = Path(root) if root is not None else ROOT / "data"
    rng = np.random.default_rng(seed)

    # Classification
    for split, n_per in (("train", 60), ("val", 15)):
        imgs, labels = [], []
        for cid in range(3):
            for _ in range(n_per):
                img, _ = make_classify_example(rng, cid, hard_mode=hard_mode)
                imgs.append(img)
                labels.append(cid)
        order = rng.permutation(len(imgs))
        imgs = np.stack(imgs, axis=0)[order]
        labels = np.asarray(labels, dtype=np.int32)[order]
        out = root / "classify" / split
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "images.npy", imgs)
        np.savez(out / "labels.npz", y_class=labels, y_binary=(labels == 1).astype(np.int32))

    # Segmentation
    for split, n in (("train", 80), ("val", 20)):
        imgs, masks = [], []
        for _ in range(n):
            img, mask = make_segment_example(rng, hard_mode=hard_mode)
            imgs.append(img)
            masks.append(mask)
        out = root / "segment" / split
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "images.npy", np.stack(imgs, axis=0))
        np.save(out / "masks.npy", np.stack(masks, axis=0))

    # Demo detection scene & previews
    demo_dir = root / "detect" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_img, demo_boxes, demo_ids, demo_mask = make_demo_scene()
    save_image(demo_dir / "scene.png", demo_img)
    np.savez(demo_dir / "scene.npz", boxes=demo_boxes, class_ids=demo_ids, mask=demo_mask)
    draw_boxes(demo_img, demo_boxes, path=demo_dir / "scene_boxes.png", title="Demo scene")
    overlay_mask(demo_img, demo_mask, path=demo_dir / "scene_mask.png")

    samples = root / "classify" / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for cid, name in enumerate(CLASS_NAMES):
        img, _ = make_classify_example(np.random.default_rng(seed + cid), cid, hard_mode=hard_mode)
        save_image(samples / f"{name}.png", img)

    print(f"Survey Corps Titan Spotter v2 data generated in {root} (hard_mode={hard_mode})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard", action="store_true", help="Enable color jitter + occlusion")
    args = parser.parse_args()
    generate(hard_mode=args.hard)
