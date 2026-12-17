
from pathlib import Path
from collections import Counter

ROOT = Path("data/raw_download_v3")
SPLITS = ["train", "valid", "test"]
NUM_CLASSES = 30

class_counts = Counter()
errors = []
empty_labels = 0
total_annotations = 0

for split in SPLITS:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = {
        p.stem for p in image_dir.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    }

    labels = {p.stem: p for p in label_dir.rglob("*.txt")}

    missing = images - labels.keys()
    orphan = labels.keys() - images

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing))
    print("Orphan labels:", len(orphan))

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
                total_annotations += 1

            except Exception as e:
                errors.append(
                    f"{split}/{path.name}:{line_no}: {e}"
                )

print("\n========== HASIL VALIDASI ==========")
print("Total anotasi:", total_annotations)
print("Label kosong:", empty_labels)
print("Jumlah kelas ditemukan:", len(class_counts))
print("Total kesalahan:", len(errors))

print("\nDistribusi kelas:")
for cls in range(NUM_CLASSES):
    print(f"Class {cls}: {class_counts[cls]}")

if errors:
    print("\nContoh kesalahan:")
    for error in errors[:20]:
        print(error)
