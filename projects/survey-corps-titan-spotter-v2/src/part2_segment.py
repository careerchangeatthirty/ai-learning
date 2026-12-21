"""Part 2: Segmentation masks, sparse CCE, Functional API residual block & CAM-style heatmap."""

from __future__ import annotations

import numpy as np


def one_hot_mask(mask: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Convert integer mask (B, H, W) to float one-hot (B, H, W, C) without Python loops."""
    raise NotImplementedError("Implement one_hot_mask.")


def sparse_cce(probs: np.ndarray, mask: np.ndarray, eps: float = 1e-7) -> float:
    """Sparse categorical crossentropy using np.take_along_axis."""
    raise NotImplementedError("Implement sparse_cce.")


def residual_projection_params(in_c: int, out_c: int, stride: int = 1) -> dict:
    """Return dict: kernel_shape=(1, 1, in_c, out_c), bias_shape=(out_c,), stride, note."""
    raise NotImplementedError("Implement residual_projection_params.")


def build_residual_block(inputs, filters: int):
    """Functional API residual block: two 3x3 convs + skip Add (with 1x1 projection if needed)."""
    raise NotImplementedError("Implement build_residual_block using Functional API.")


def build_segmenter(input_shape=(64, 64, 3), n_classes: int = 3):
    """Fully convolutional segmenter outputting (B, H, W, n_classes) softmax probabilities."""
    raise NotImplementedError("Implement build_segmenter.")


def interpret_activations(model, image: np.ndarray) -> dict:
    """Return {'heatmap': (H, W) array} from mean channel activations of the last Conv2D layer."""
    raise NotImplementedError("Implement interpret_activations.")
