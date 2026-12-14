from PIL import Image

from src.data.validate import validate_split


def _create_dummy_sample(split_dir, name: str, label_content: str | None = None):
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    image_path = images_dir / f"{name}.jpg"
    Image.new("RGB", (64, 64), color=(0, 128, 255)).save(image_path)

    if label_content is not None:
        (labels_dir / f"{name}.txt").write_text(label_content, encoding="utf-8")


def test_validate_split_valid_dataset(tmp_path):
    split_dir = tmp_path / "train"
    _create_dummy_sample(split_dir, "sample_01", "0 0.5 0.5 0.2 0.2\n")

    result = validate_split(tmp_path, "train", expected_classes=30)

    assert result["validation_status"] == "VALID"
    assert result["images"] == 1
    assert result["labels"] == 1
    assert result["annotations"] == 1
    assert result["errors"] == []


def test_validate_split_missing_label_is_invalid(tmp_path):
    split_dir = tmp_path / "train"
    _create_dummy_sample(split_dir, "sample_02", label_content=None)

    result = validate_split(tmp_path, "train", expected_classes=30)

    assert result["validation_status"] == "INVALID"
    assert result["missing_labels"] == 1


def test_validate_split_out_of_range_class_is_invalid(tmp_path):
    split_dir = tmp_path / "train"
    _create_dummy_sample(split_dir, "sample_03", "99 0.5 0.5 0.2 0.2\n")

    result = validate_split(tmp_path, "train", expected_classes=30)

    assert result["validation_status"] == "INVALID"
    assert any("class_id di luar rentang" in err for err in result["errors"])