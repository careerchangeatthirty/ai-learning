import numpy as np
import pytest

from src import part2_segment as p2


def test_one_hot_mask():
    mask = np.array([[[0, 1], [2, 0]]], dtype=np.int32)
    oh = p2.one_hot_mask(mask, n_classes=3)
    assert oh.shape == (1, 2, 2, 3)
    assert np.allclose(oh.sum(axis=-1), 1.0)


def test_sparse_cce():
    probs = np.array([[[[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]]], dtype=np.float32)
    mask = np.array([[[0, 1]]], dtype=np.int32)
    loss = p2.sparse_cce(probs, mask)
    expected = -np.mean(np.log([0.9, 0.8]))
    assert np.isclose(loss, expected, atol=1e-5)


def test_residual_projection_params():
    info = p2.residual_projection_params(16, 32, stride=2)
    assert info["kernel_shape"] == (1, 1, 16, 32)
    assert info["bias_shape"] == (32,)


def test_build_residual_block():
    tf = pytest.importorskip("tensorflow")
    inp = tf.keras.Input(shape=(16, 16, 8))
    out = p2.build_residual_block(inp, filters=16)
    model = tf.keras.Model(inp, out)
    y = model(np.zeros((2, 16, 16, 8), dtype=np.float32))
    assert y.shape == (2, 16, 16, 16)


def test_build_segmenter_and_interpret():
    pytest.importorskip("tensorflow")
    model = p2.build_segmenter((64, 64, 3), n_classes=3)
    x = np.random.randn(2, 64, 64, 3).astype(np.float32)
    y = model(x).numpy()
    assert y.shape == (2, 64, 64, 3)
    np.testing.assert_allclose(y.sum(axis=-1), 1.0, atol=1e-5)
    res = p2.interpret_activations(model, x[0])
    assert res["heatmap"].shape == (64, 64)
