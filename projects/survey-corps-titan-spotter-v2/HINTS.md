# Hints — Survey Corps Titan Spotter (v2)

Run `pytest` first. Read the docstring. Open the next hint only when stuck.

## Part 0 — Keras APIs (Ch. 7)

### `build_multihead_functional`
- **Hint 1:** Use `keras.Input(shape=input_shape)` and pass tensors through layers like Python functions.
- **Hint 2:** Build one shared conv trunk (`Conv2D` -> `GlobalAveragePooling2D`), then branch into two `Dense` outputs.
- **Hint 3:** Return `keras.Model(inputs=inputs, outputs={"class_logits": class_out, "size_pred": size_out})`.

### `TitanTrunkSubclass`
- **Hint 1:** Define layers in `__init__` and wire the forward pass in `call(self, inputs, training=False)`.
- **Hint 2:** Forward `training=training` to `Dropout` (or `BatchNormalization`).

### `CustomStepModel`
- **Hint 1:** Override `train_step(self, data)`: unpack `x, y = data`, run forward pass inside `tf.GradientTape`, compute `self.compiled_loss(y, y_pred)`, apply gradients with `self.optimizer.apply_gradients(...)`.
- **Hint 2:** Update metrics with `self.compiled_metrics.update_state(y, y_pred)` and return `{m.name: m.result() for m in self.metrics}`.

### `RunningMeanMetric`
- **Hint 1:** Subclass `keras.metrics.Metric`, create `self.total` and `self.count` via `self.add_weight(..., initializer="zeros")`.
- **Hint 2:** `update_state` adds `tf.reduce_sum(values)` and `tf.cast(tf.size(values), tf.float32)`; `result` divides `total / (count + 1e-7)`.

## Part 1 — Classification

### `conv_output_shape`
- `valid`: `floor((in - k) / stride) + 1` per axis. `same`: `ceil(in / stride)` = `(in + stride - 1) // stride`.

### `conv_param_count`
- `kh * kw * in_c * out_c` + (`out_c` if `include_bias` else `0`).

### `inverted_dropout`
- If `not training` or `rate == 0`: return `x` unchanged. Else `mask = rng.random(x.shape) >= rate`, return `x * mask / (1.0 - rate)`.

### `choose_head`
- `multiclass3`: `last_units=3`, `activation="softmax"`, `loss="sparse_categorical_crossentropy"`.
- `binary`: `last_units=1`, `activation="sigmoid"`, `loss="binary_crossentropy"`.

### `sgd_momentum_update`
- `v_new = mu * velocity + grad`; `w_new = weight - lr * v_new`.

### `assert_kernel_grad_shape`
- Assert `np.asarray(grad).shape == (kh, kw, in_c, out_c)`.

## Part 2 — Segmentation & Residual

### `one_hot_mask`
- `np.eye(n_classes)[mask]` gives `(B, H, W, C)` directly with no Python loops.

### `sparse_cce`
- `p_correct = np.take_along_axis(probs, mask[..., None], axis=-1)` -> `-np.mean(np.log(p_correct + eps))`.

### `residual_projection_params`
- `kernel_shape = (1, 1, in_c, out_c)`, `bias_shape = (out_c,)`, note that pooling preserves channel count.

### `build_residual_block`
- Use Functional API: `x = Conv2D(filters, 3, padding="same", activation="relu")(inputs)` -> `x = Conv2D(filters, 3, padding="same")(x)`. If `inputs.shape[-1] != filters`, project `shortcut = Conv2D(filters, 1)(inputs)` else `shortcut = inputs`. Return `layers.ReLU()(layers.Add()([x, shortcut]))`.

## Part 3 — Detection

### `to_relative` / `to_pixels`
- Scale by `(width, height, width, height)` — x uses width, y uses height.

### `flip_left_right`
- Image: `image[:, ::-1]`. Boxes: `x1_new = W - x2_old`, `x2_new = W - x1_old`, y unchanged.

### `resize_with_boxes`
- `sx = new_w / old_w`, `sy = new_h / old_h`. Scale x cols `(0, 2)` by `sx`, y cols `(1, 3)` by `sy`. Use `src.viz._nearest_resize`.

### `iou_one_vs_many` / `pairwise_iou`
- Use broadcasting `boxes_a[:, None, :]` against `boxes_b[None, :, :]`. Clip intersection width/height at `0`.

### `nms`
- Sort by descending score. Repeatedly pick the top index, compute `iou_one_vs_many` against remaining indices, drop those with `IoU >= thresh`.

### `assign_to_grid`
- `cx, cy` from box center, multiply by `n_grid`, floor & clip for `(cell_y, cell_x)`, fractional part for `(tx, ty)`, `tw, th` for width/height. Last-write-wins on collision.

### `detection_loss`
- Objectness BCE over all `(B, S, S)` cells + box MSE on responsible cells + sparse CCE on responsible cells.
