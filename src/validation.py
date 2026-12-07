from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image


def validate_yolo_box(values: Iterable[float]) -> bool:
    """Validasi satu baris label YOLO: [class_id, x_center, y_center, width, height]."""
    items = list(values)
    if len(items) != 5:
        return False

    class_id, x_center, y_center, width, height = items
    if not isinstance(class_id, (int, float)) or isinstance(class_id, bool):
        return False
    if float(class_id) < 0 or not float(class_id).is_integer():
        return False

    coords = [x_center, y_center, width, height]
    if any(not isinstance(c, (int, float)) or isinstance(c, bool) for c in coords):
        return False
    if any(np.isnan(c) or np.isinf(c) for c in coords):
        return False

    return (
        0.0 <= float(x_center) <= 1.0
        and 0.0 <= float(y_center) <= 1.0
        and 0.0 < float(width) <= 1.0
        and 0.0 < float(height) <= 1.0
    )


def validate_yolo_label_lines(lines: Iterable[str]) -> Tuple[bool, int]:
    """Validasi kumpulan baris teks label YOLO; mengembalikan (is_valid, valid_count)."""
    count = 0
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            return False, count
        try:
            cls_idx = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            return False, count
        if not validate_yolo_box([cls_idx, *coords]):
            return False, count
        count += 1
    return True, count


def prepare_image_for_inference(
    image_path: str | Path, target_size: Tuple[int, int] = (640, 640)
) -> np.ndarray:
    """Memuat gambar menjadi array RGB berukuran target (height, width, 3) uint8."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")

    with Image.open(path) as img:
        rgb_img = img.convert("RGB")
        resized_img = rgb_img.resize((target_size[1], target_size[0]))
        arr = np.asarray(resized_img, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Bentuk array gambar tidak valid: {arr.shape}")
    return arr
