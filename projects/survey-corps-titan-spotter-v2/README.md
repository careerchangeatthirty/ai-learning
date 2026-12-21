# Survey Corps Titan Spotter (v2 — All-Encompassing Edition)

An end-to-end, grassroots deep learning lab covering **Chollet *Deep Learning with Python* Chapters 7–12**: Keras APIs (Functional, Subclassing, custom `train_step`/metrics), CNNs & scratch `GradientTape` training, segmentation & residual architectures, convnet interpretability, and object detection (box math, vectorization, NMS, grid assignment, and custom losses).

Synthetic Attack on Titan wall scenes let you train fast on CPU and visually verify every box transform.

## Structure

- `ASSIGNMENT.md` — Full briefing, learning roadmap, shape contracts, and acceptance criteria.
- `HINTS.md` — Tiered hints (open only after running `pytest` and reading the docstring).
- `generate_data.py` — Deterministic synthetic dataset generator (with optional `hard_mode=True` jitter/occlusion).
- `src/viz.py` — Working image, mask, and box drawing helpers (already implemented).
- `src/part0_keras_apis.py` — **NEW (Ch. 7):** Functional API multi-head DAG, Model Subclassing, custom `train_step()`, custom `Metric`.
- `src/part1_classify.py` — Conv math, output-head traps, inverted dropout, momentum, tiny convnet, scratch `GradientTape` step.
- `src/part2_segment.py` — One-hot vs. sparse CCE, residual 1×1 projection, Functional API residual block, 1×1 segmenter, CAM-style activation heatmap.
- `src/part3_detect.py` — Vectorized box transforms, flip/resize reflection math, broadcasting IoU, NMS, YOLO-style grid assignment, multi-term detection loss.
- `tests/` — Pytest suites for every part (`test_part0.py` through `test_part3.py`).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python generate_data.py
pytest
```

NumPy tests run without TensorFlow; Keras/TF tests automatically skip via `pytest.importorskip("tensorflow")` if TF is not installed.

## Running by Part

```bash
pytest tests/test_part0.py   # Ch. 7: Keras APIs & custom train_step
pytest tests/test_part1.py   # Ch. 8: Classification, losses & GradientTape
pytest tests/test_part2.py   # Ch. 9-10: Segmentation, residual & interpretability
pytest tests/test_part3.py   # Ch. 11-12: Detection box-lab, NMS & custom loss
```

To test whether your classifier relies on simple color shortcuts, run:

```bash
python generate_data.py --hard
```
