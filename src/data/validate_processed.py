
from pathlib import Path
from collections import Counter
import json
import csv
import hashlib

ROOT = Path("data/processed_v2")
REPORT = Path("reports/k1")
NUM_CLASSES = 30
SPLITS = ["train", "valid", "test", "batch_new"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

REPORT.mkdir(parents=True, exist_ok=True)

results = []
errors = []

for split in SPLITS:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = {
        p.stem: p
        for p in image_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    }

    labels = {
        p.stem: p
        for p in label_dir.rglob("*.txt")
    }

    missing = set(images) - set(labels)
    orphan = set(labels) - set(images)

    class_counts = Counter()
    annotations = 0
    empty_labels = 0

    for stem in missing:
        errors.append(f"{split}: missing label {stem}")

    for stem in orphan:
        errors.append(f"{split}: orphan label {stem}")

    for stem, path in labels.items():
        lines = path.read_text(encoding="utf-8").splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line_no, line in enumerate(lines, 1):
            parts = line.split()

            try:
                if len(parts) != 5:
                    raise ValueError("Format bukan 5 kolom")

                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if not 0 <= cls < NUM_CLASSES:
                    raise ValueError("ID kelas di luar rentang")

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    raise ValueError("Koordinat di luar rentang")

                if w <= 0 or h <= 0:
                    raise ValueError("Ukuran bounding box tidak valid")

                class_counts[cls] += 1
                annotations += 1

            except Exception as e:
                errors.append(f"{split}/{path.name}:{line_no}: {e}")

    status = (
        "VALID"
        if not missing and not orphan and not empty_labels
        and not any(e.startswith(f"{split}/") or e.startswith(f"{split}:") for e in errors)
        else "INVALID"
    )

    results.append({
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "annotations": annotations,
        "missing_labels": len(missing),
        "orphan_labels": len(orphan),
        "empty_labels": empty_labels,
        "classes_found": len(class_counts),
        "validation_status": status,
        "errors": [
            e for e in errors
            if e.startswith(f"{split}/") or e.startswith(f"{split}:")
        ]
    })

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Annotations:", annotations)
    print("Classes:", len(class_counts))
    print("Missing:", len(missing))
    print("Orphan:", len(orphan))
    print("Empty labels:", empty_labels)
    print("Status:", status)

validation_path = REPORT / "validation_report.json"
validation_path.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

csv_path = REPORT / "validation_report.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split", "images", "labels", "annotations",
            "missing_labels", "orphan_labels", "empty_labels",
            "classes_found", "validation_status"
        ]
    )
    writer.writeheader()

    for result in results:
        writer.writerow({
            key: result[key]
            for key in writer.fieldnames
        })

manifest_path = ROOT / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

version_report = {
    "dataset_version": manifest["dataset_version"],
    "source": manifest["source"],
    "workspace": manifest["workspace"],
    "project": manifest["project"],
    "roboflow_version": manifest["version"],
    "random_state": manifest["random_state"],
    "sampling_unit": manifest["sampling_unit"],
    "sampling_method": manifest["sampling_method"],
    "manifest_sha256": manifest["sha256"],
    "split_counts": manifest["split_counts"],
    "validation_status": (
        "VALID"
        if all(r["validation_status"] == "VALID" for r in results)
        else "INVALID"
    )
}

version_path = REPORT / "dataset_version.json"
version_path.write_text(
    json.dumps(version_report, indent=4),
    encoding="utf-8"
)

print("\n========== RINGKASAN ==========")
print("Total gambar:", sum(r["images"] for r in results))
print("Total anotasi:", sum(r["annotations"] for r in results))
print("Total kesalahan:", len(errors))
print("Status keseluruhan:", version_report["validation_status"])
print("Laporan tersimpan di:", REPORT)
