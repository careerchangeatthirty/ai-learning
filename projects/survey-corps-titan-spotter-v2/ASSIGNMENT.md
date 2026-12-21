# Survey Corps Titan Spotter (v2) — Assignment

A complete, progressive CNN and Keras engineering lab spanning **Chollet *Deep Learning with Python* Chapters 7–12**. You already know how to build an MLP with backprop from scratch—so this pack skips toy `model.fit()` wrappers and drills the real mechanics: API design, shapes, losses, broadcasting, coordinate transforms, and custom training loops.

## Why v2?

Version 1 jumped straight from scratch MLPs to CNNs (Ch. 8–12), skipping **Chapter 7 (A deep dive on Keras)**. Version 2 adds **Part 0** to close that gap and wires Functional API patterns directly into Parts 2 and 3.

## Paced Sessions (25–40 minutes each)

1. **Setup + Data Inspection.** Install dependencies, run `python generate_data.py`, inspect preview PNGs in `data/classify/samples/`, `data/segment/samples/`, and `data/detect/demo/`.
2. **Part 0 — Keras APIs (Ch. 7).** `build_multihead_functional`, `TitanTrunkSubclass`, `CustomStepModel`, `RunningMeanMetric`.
3. **Part 1 — NumPy Core (Ch. 8).** `conv_output_shape`, `conv_param_count`, `choose_head`, `inverted_dropout`, `sgd_momentum_update`, `assert_kernel_grad_shape`.
4. **Part 1 — Keras + GradientTape.** `build_tiny_convnet`, `train_one_step` (no `model.fit()`, update via `assign_sub`). Train on `data/classify/` to >0.85 val accuracy.
5. **Part 2 — Masks, Losses & Residual Blocks.** `one_hot_mask`, `sparse_cce`, `residual_projection_params`, `build_residual_block` (Functional API skip connection), `build_segmenter` (1×1 head), `interpret_activations`.
6. **Part 3A — Box Lab.** `to_relative`, `to_pixels`, `flip_left_right`, `resize_with_boxes`, `iou_one_vs_many`, `pairwise_iou`, `nms`. Save before/after PNGs to `outputs/` using `src.viz.draw_boxes`.
7. **Part 3B — Grid & Custom Detection Loss.** `assign_to_grid`, `detection_loss`. Stretch: generate noisy scout detections and verify NMS keeps ~1 box per Titan.
8. **Hard Mode Ablation (Optional).** Run `python generate_data.py --hard` (adds color jitter and random occlusion) and observe where color-only shortcuts fail.

## Shape Contract Table

| Item | Shape / Convention |
| --- | --- |
| Classify image | `(64, 64, 3)` uint8 RGB, single Titan |
| `y_class` | `(N,)` int in `{0, 1, 2}` — pure / abnormal / colossal |
| `y_binary` | `(N,)` int, `1` iff abnormal (sigmoid drill) |
| Segment image + mask | image `(64, 64, 3)`, mask `(H, W)` int (`0=sky, 1=wall, 2=titan`) |
| One-hot mask | `(B, H, W, C)` |
| Detect scene | `(480, 640, 3)` — H=480, W=640 |
| Boxes | `(N, 4)` xyxy `(left, top, right, bottom)` |
| Relative boxes | x divided by **W (640)**, y divided by **H (480)** |
| Conv kernel + grad | `(kh, kw, in_c, out_c)` — never flattened |
| Dropout mask | exact `x.shape`, never `(B, 1)` |

## Acceptance Criteria

- All tests green: `pytest`
- Part 1 README note: explain why `Dense(1, softmax)` cannot learn and why dropout masks must match `x.shape`.
- Part 2 README note: explain when to use `(B, H, W)` + sparse CCE vs. `(B, H, W, C)` + CCE.
- Part 3 README note: explain why `x1`/`x2` must swap after a horizontal flip and why resize scales `x` and `y` independently.
- Before/after PNGs of flip, resize, and NMS saved in `outputs/`.
