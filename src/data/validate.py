import argparse
import csv
import json
import math
from pathlib import Path
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "valid", "test", "batch_new"]


def validate_split(dataset_dir, split, expected_classes=30):
    split_dir = Path(dataset_dir) / split
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"

    errors = []

    images = sorted(
        p for p in image_dir.glob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ) if image_dir.exists() else []

    labels = sorted(label_dir.glob("*.txt")) if label_dir.exists() else []

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    if not image_dir.exists():
        errors.append("Direktori images tidak ditemukan.")
    if not label_dir.exists():
        errors.append("Direktori labels tidak ditemukan.")
    if missing_labels:
        errors.append(f"{len(missing_labels)} gambar tanpa label.")
    if orphan_labels:
        errors.append(f"{len(orphan_labels)} label tanpa gambar.")

    for image in images:
        try:
            with Image.open(image) as img:
                img.verify()
        except Exception:
            errors.append(f"Gambar rusak: {image.name}")

    annotations = 0

    for label in labels:
        try:
            lines = label.read_text(encoding="utf-8").splitlines()

            for number, line in enumerate(lines, 1):
                values = line.split()

                if len(values) != 5:
                    errors.append(f"{label.name}:{number} format harus 5 kolom.")
                    continue

                try:
                    class_id = int(values[0])
                    bbox = [float(x) for x in values[1:]]
                except ValueError:
                    errors.append(f"{label.name}:{number} tipe data tidak valid.")
                    continue

                if not all(math.isfinite(x) for x in bbox):
                    errors.append(f"{label.name}:{number} nilai NaN/infinity.")
                    continue

                if not 0 <= class_id < expected_classes:
                    errors.append(f"{label.name}:{number} class_id di luar rentang.")

                if not all(0 <= x <= 1 for x in bbox):
                    errors.append(f"{label.name}:{number} bbox di luar rentang [0,1].")

                if bbox[2] <= 0 or bbox[3] <= 0:
                    errors.append(f"{label.name}:{number} width/height tidak valid.")

                annotations += 1

        except UnicodeDecodeError:
            errors.append(f"Label tidak dapat dibaca: {label.name}")

    return {
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "annotations": annotations,
        "missing_labels": len(missing_labels),
        "orphan_labels": len(orphan_labels),
        "validation_status": "VALID" if not errors else "INVALID",
        "errors": errors
    }


def validate_dataset(dataset_dir, report_dir, expected_classes=30):
    results = [
        validate_split(dataset_dir, split, expected_classes)
        for split in SPLITS
    ]

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / "validation_report.json").write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    fields = [
        "split", "images", "labels", "annotations",
        "missing_labels", "orphan_labels", "validation_status"
    ]

    with open(report_dir / "validation_report.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result[key] for key in fields})

    for result in results:
        print(
            f"{result['split']}: {result['validation_status']} | "
            f"{result['images']} gambar | {result['labels']} label | "
            f"{result['annotations']} anotasi"
        )
        for error in result["errors"]:
            print(" -", error)

    success = all(r["validation_status"] == "VALID" for r in results)
    print("\\nHasil keseluruhan:", "VALID" if success else "INVALID")
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/processed")
    parser.add_argument("--report-dir", default="reports/k1")
    parser.add_argument("--expected-classes", type=int, default=30)
    args = parser.parse_args()

    if not validate_dataset(
        args.dataset_dir, args.report_dir, args.expected_classes
    ):
        raise SystemExit(1)
