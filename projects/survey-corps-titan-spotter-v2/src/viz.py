"""Working visualization and image helpers for Survey Corps Titan Spotter."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, image)


def _nearest_resize(image: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Nearest-neighbor resize for (H, W) or (H, W, C) arrays."""
    old_h, old_w = image.shape[:2]
    row_idx = (np.arange(new_h) * old_h // new_h).clip(0, old_h - 1)
    col_idx = (np.arange(new_w) * old_w // new_w).clip(0, old_w - 1)
    return image[row_idx[:, None], col_idx[None, :]]


def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray | None = None,
    labels: list[str] | None = None,
    path: str | Path | None = None,
    title: str | None = None,
) -> None:
    fig, ax = plt.subplots(1, figsize=(8, 6))
    ax.imshow(image)
    for i, box in enumerate(np.asarray(boxes)):
        x1, y1, x2, y2 = box
        rect = patches.Rectangle(
            (x1, y1),
            width=x2 - x1,
            height=y2 - y1,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
        text_parts = []
        if labels is not None and i < len(labels):
            text_parts.append(str(labels[i]))
        if scores is not None and i < len(scores):
            text_parts.append(f"{float(scores[i]):.2f}")
        if text_parts:
            ax.text(
                x1, max(0, y1 - 4), " ".join(text_parts),
                color="black", fontsize=8,
                bbox=dict(facecolor="lime", alpha=0.7, pad=1),
            )
    if title:
        ax.set_title(title)
    ax.axis("off")
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=100)
    plt.close(fig)


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    path: str | Path | None = None,
    alpha: float = 0.45,
) -> None:
    palette = np.array(
        [[90, 150, 210], [130, 130, 140], [220, 60, 60]], dtype=np.float32
    )
    colored = palette[np.clip(mask, 0, len(palette) - 1)]
    blended = ((1 - alpha) * image.astype(np.float32) + alpha * colored).clip(0, 255).astype(np.uint8)
    if path is not None:
        save_image(path, blended)


def box_interior_color_fraction(
    image: np.ndarray,
    box: np.ndarray,
    color: tuple[int, int, int] | np.ndarray,
    tol: int = 5,
) -> float:
    """Fraction of pixels inside box (xyxy) within tolerance of `color`."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = image[y1:y2, x1:x2].astype(np.int32)
    target = np.asarray(color, dtype=np.int32)
    matches = np.all(np.abs(crop - target) <= tol, axis=-1)
    return float(np.mean(matches))
