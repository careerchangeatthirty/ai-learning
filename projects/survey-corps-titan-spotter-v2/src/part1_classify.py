"""Part 1: CNN fundamentals, heads/losses, dropout, momentum & GradientTape."""

from __future__ import annotations

import numpy as np


def conv_output_shape(
    in_h: int,
    in_w: int,
    kh: int,
    kw: int,
    stride: int = 1,
    padding: str = "valid",
) -> tuple[int, int]:
    """Compute (out_h, out_w) using TensorFlow 'valid' / 'same' conventions."""
    raise NotImplementedError("Implement conv_output_shape.")


def conv_param_count(
    kh: int,
    kw: int,
    in_c: int,
    out_c: int,
    include_bias: bool = True,
) -> int:
    """Return total trainable parameter count for a Conv2D layer."""
    raise NotImplementedError("Implement conv_param_count.")


def inverted_dropout(
    x: np.ndarray,
    rate: float,
    training: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Elementwise inverted dropout. `rate` is the DROP probability."""
    raise NotImplementedError("Implement inverted_dropout.")


def choose_head(task: str) -> dict:
    """Return dict with keys: last_units, activation, loss, target_shape_note.

    Valid tasks: "multiclass3" or "binary".
    Remember: Dense(1, softmax) always outputs 1.0 and learns nothing!
    """
    raise NotImplementedError("Implement choose_head.")


def sgd_momentum_update(
    weight: np.ndarray,
    grad: np.ndarray,
    velocity: np.ndarray,
    lr: float = 0.01,
    mu: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Classic momentum update: v = mu * v + grad; w = w - lr * v. Returns (w_new, v_new)."""
    raise NotImplementedError("Implement sgd_momentum_update.")


def assert_kernel_grad_shape(grad: np.ndarray, kh: int, kw: int, in_c: int, out_c: int) -> None:
    """Raise AssertionError if grad.shape != (kh, kw, in_c, out_c)."""
    raise NotImplementedError("Implement assert_kernel_grad_shape.")


def build_tiny_convnet(input_shape=(64, 64, 3), n_classes: int = 3):
    """Build (do not compile/fit) a small Conv2D classifier ending in softmax."""
    raise NotImplementedError("Implement build_tiny_convnet.")


def train_one_step(model, x_batch, y_batch, lr: float = 1e-3) -> float:
    """Run one GradientTape step with sparse CCE and update variables via assign_sub."""
    raise NotImplementedError("Implement train_one_step.")
