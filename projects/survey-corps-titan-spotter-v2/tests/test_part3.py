import numpy as np

from src import part3_detect as p3
from src.viz import box_interior_color_fraction


def test_relative_and_pixels_roundtrip():
    boxes = np.array([[80, 40, 240, 180], [320, 120, 480, 360]], dtype=np.float64)
    rel = p3.to_relative(boxes, width=640, height=480)
    assert np.allclose(rel[0], [80 / 640, 40 / 480, 240 / 640, 180 / 480])
    np.testing.assert_allclose(p3.to_pixels(rel, 640, 480), boxes)


def test_flip_left_right():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    box = np.array([[80, 40, 240, 180]], dtype=np.float64)
    img[40:180, 80:240] = (220, 170, 110)
    flipped_img, flipped_boxes = p3.flip_left_right(img, box)
    np.testing.assert_allclose(flipped_boxes[0], [400, 40, 560, 180])
    assert box_interior_color_fraction(flipped_img, flipped_boxes[0], (220, 170, 110)) > 0.99


def test_resize_with_boxes():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    box = np.array([[320, 120, 480, 360]], dtype=np.float64)
    img[120:360, 320:480] = (70, 190, 90)
    r_img, r_boxes = p3.resize_with_boxes(img, box, new_h=224, new_w=224)
    np.testing.assert_allclose(r_boxes[0], [112, 56, 168, 168])
    assert box_interior_color_fraction(r_img, r_boxes[0], (70, 190, 90)) > 0.99


def test_iou_and_nms():
    boxes = np.array([
        [0, 0, 10, 10],
        [1, 1, 11, 11],
        [50, 50, 60, 60],
    ], dtype=np.float64)
    scores = np.array([0.9, 0.8, 0.7])
    mat = p3.pairwise_iou(boxes, boxes)
    assert mat.shape == (3, 3)
    assert np.isclose(mat[0, 0], 1.0)
    assert np.isclose(mat[0, 2], 0.0)
    keep = p3.nms(boxes, scores, thresh=0.5)
    assert list(keep) == [0, 2]


def test_assign_to_grid_and_loss():
    boxes_rel = np.array([[0.1, 0.1, 0.3, 0.3]], dtype=np.float64)
    assigned = p3.assign_to_grid(boxes_rel, n_grid=7)
    assert assigned["objectness"].shape == (7, 7)
    assert assigned["objectness"].sum() == 1.0

    pred = {
        "objectness": np.zeros((1, 7, 7), dtype=np.float64),
        "boxes": np.zeros((1, 7, 7, 4), dtype=np.float64),
        "class_probs": np.zeros((1, 7, 7, 3), dtype=np.float64),
    }
    pred["objectness"][0, 1, 1] = 1.0
    pred["class_probs"][0, 1, 1, 0] = 1.0
    target = {
        "objectness": pred["objectness"].copy(),
        "boxes": pred["boxes"].copy(),
        "class_ids": np.zeros((1, 7, 7), dtype=np.int32),
    }
    assert p3.detection_loss(pred, target) < 1e-5
