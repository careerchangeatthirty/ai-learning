import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src import part0_keras_apis as p0


def test_build_multihead_functional():
    model = p0.build_multihead_functional((64, 64, 3), n_classes=3)
    x = np.zeros((2, 64, 64, 3), dtype=np.float32)
    out = model(x)
    assert isinstance(out, dict)
    assert out["class_logits"].shape == (2, 3)
    assert out["size_pred"].shape == (2, 2)


def test_make_subclass_trunk():
    model = p0.make_subclass_trunk(n_classes=3, dropout_rate=0.2)
    x = np.random.randn(4, 64, 64, 3).astype(np.float32)
    out = model(x, training=False)
    assert out.shape == (4, 3)
    np.testing.assert_allclose(out.numpy().sum(axis=-1), 1.0, atol=1e-5)


def test_custom_step_model_runs():
    base = p0.make_subclass_trunk(n_classes=3)
    wrapped = p0.make_custom_step_model(base)
    wrapped.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    x = np.random.randn(4, 64, 64, 3).astype(np.float32)
    y = np.array([0, 1, 2, 1], dtype=np.int32)
    logs = wrapped.train_step((x, y))
    assert "loss" in logs


def test_running_mean_metric():
    m = p0.make_running_mean_metric()
    m.update_state(tf.constant([2.0, 4.0]))
    m.update_state(tf.constant([6.0]))
    assert np.isclose(m.result().numpy(), 4.0, atol=1e-5)
    m.reset_state()
    assert np.isclose(m.result().numpy(), 0.0, atol=1e-5)
