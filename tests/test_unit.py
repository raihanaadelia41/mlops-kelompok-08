from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.validation import (
    prepare_image_for_inference,
    validate_yolo_box,
    validate_yolo_label_lines,
)


def test_valid_box():
    assert validate_yolo_box([2, 0.5, 0.5, 0.2, 0.2])


def test_invalid_box_out_of_bounds():
    assert not validate_yolo_box([2, 1.5, 0.5, 0.2, 0.2])


def test_invalid_box_zero_width():
    assert not validate_yolo_box([0, 0.5, 0.5, 0.0, 0.2])


def test_invalid_box_wrong_length():
    assert not validate_yolo_box([1, 0.5, 0.5, 0.2])


def test_validate_yolo_label_lines():
    ok, count = validate_yolo_label_lines([
        "2 0.50 0.50 0.20 0.20\n",
        "14 0.30 0.40 0.15 0.25\n",
    ])
    assert ok is True
    assert count == 2

    bad_ok, _ = validate_yolo_label_lines(["2 1.20 0.50 0.20 0.20"])
    assert bad_ok is False


def test_prepare_image_for_inference(tmp_path: Path):
    sample_file = tmp_path / "sample.png"
    img = Image.new("RGB", (320, 240), color=(180, 40, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 150], fill=(255, 255, 255))
    img.save(sample_file)

    arr = prepare_image_for_inference(sample_file, target_size=(640, 640))
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (640, 640, 3)
    assert arr.dtype == np.uint8
