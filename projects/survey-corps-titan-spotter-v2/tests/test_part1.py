import numpy as np
import pytest

from src import part1_classify as p1


def test_conv_output_shape():
    assert p1.conv_output_shape(64, 64, 3, 3, stride=1, padding="valid") == (62, 62)
    assert p1.conv_output_shape(64, 64, 3, 3, stride=2, padding="same") == (32, 32)
    assert p1.conv_output_shape(5, 5, 3, 3, stride=2, padding="same") == (3, 3)


def test_conv_param_count():
    assert p1.conv_param_count(3, 3, 3, 16, include_bias=True) == 448
    assert p1.conv_param_count(3, 3, 3, 16, include_bias=False) == 432


def test_inverted_dropout():
    rng = np.random.default_rng(0)
    x = np.ones((1000, 10), dtype=np.float32)
    out = p1.inverted_dropout(x, rate=0.25, training=True, rng=rng)
    assert out.shape == x.shape
    assert np.isclose(out.mean(), 1.0, atol=0.05)
    np.testing.assert_allclose(p1.inverted_dropout(x, rate=0.5, training=False), x)


def test_choose_head():
    mc = p1.choose_head("multiclass3")
    assert mc["last_units"] == 3 and mc["activation"] == "softmax"
    bn = p1.choose_head("binary")
    assert bn["last_units"] == 1 and bn["activation"] == "sigmoid"


def test_sgd_momentum_update():
    w = np.array([1.0, 2.0])
    v = np.zeros_like(w)
    g1 = np.array([1.0, 0.0])
    w1, v1 = p1.sgd_momentum_update(w, g1, v, lr=0.1, mu=0.9)
    assert np.allclose(v1, g1)
    assert np.allclose(w1, w - 0.1 * v1)
    g2 = np.array([0.0, 1.0])
    w2, v2 = p1.sgd_momentum_update(w1, g2, v1, lr=0.1, mu=0.9)
    assert np.allclose(v2, 0.9 * g1 + g2)


def test_assert_kernel_grad_shape():
    p1.assert_kernel_grad_shape(np.zeros((3, 3, 3, 16)), 3, 3, 3, 16)
    with pytest.raises(AssertionError):
        p1.assert_kernel_grad_shape(np.zeros((16, 27)), 3, 3, 3, 16)


def test_build_and_step():
    tf = pytest.importorskip("tensorflow")
    model = p1.build_tiny_convnet((64, 64, 3), n_classes=3)
    x = np.random.randn(4, 64, 64, 3).astype(np.float32)
    y = np.array([0, 1, 2, 0], dtype=np.int32)
    loss = p1.train_one_step(model, x, y, lr=1e-3)
    assert isinstance(loss, float) and np.isfinite(loss)
