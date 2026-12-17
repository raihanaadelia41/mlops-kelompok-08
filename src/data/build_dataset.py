
from pathlib import Path
from collections import defaultdict, Counter
import random
import re
import shutil
import json
import hashlib
import numpy as np

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT = Path("data/raw_download_v3")
OUT = Path("data/processed_v2")

SEED = 42
NUM_CLASSES = 30

TARGETS = {
    "train": 278,
    "batch_new": 99,
    "valid": 84,
    "test": 39
}

SPLITS = ["train", "valid", "test"]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

random.seed(SEED)
np.random.seed(SEED)


def get_source_group(image):
    match = re.match(r"^(.*)_jpg\.rf\.[^.]+$", image.stem)
    return match.group(1) if match else image.stem


def get_classes(label):
    classes = set()

    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            classes.add(int(parts[0]))

    return classes


def stratified_select(groups, count):
    keys = list(groups.keys())

    if count > len(keys):
        raise ValueError("Jumlah kandidat tidak mencukupi")

    if count == len(keys):
        return keys

    labels = np.zeros((len(keys), NUM_CLASSES), dtype=int)

    for i, key in enumerate(keys):
        for cls in groups[key]["classes"]:
            labels[i, cls] = 1

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=count,
        random_state=SEED
    )

    _, selected_idx = next(splitter.split(np.zeros(len(keys)), labels))

    return [keys[i] for i in selected_idx]


def select_train_and_batch(groups, train_count, batch_count):
    keys = list(groups.keys())

    labels = np.zeros((len(keys), NUM_CLASSES), dtype=int)

    for i, key in enumerate(keys):
        for cls in groups[key]["classes"]:
            labels[i, cls] = 1

    total = train_count + batch_count

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=len(keys) - total,
        random_state=SEED
    )

    selected_idx, _ = next(splitter.split(np.zeros(len(keys)), labels))
    selected = [keys[i] for i in selected_idx]

    selected_groups = {key: groups[key] for key in selected}

    train_keys = stratified_select(
        selected_groups,
        train_count
    )

    remaining = {
        key: groups[key]
        for key in selected
        if key not in train_keys
    }

    batch_keys = list(remaining.keys())

    return train_keys, batch_keys


def main():
    if OUT.exists():
        raise FileExistsError(
            f"{OUT} sudah ada. Jangan menimpa dataset sebelumnya."
        )

    groups = {}

    for split in SPLITS:
        split_groups = defaultdict(list)

        for image in (ROOT / split / "images").rglob("*"):
            if image.suffix.lower() not in EXTS:
                continue

            source_group = get_source_group(image)
            split_groups[source_group].append(image)

        groups[split] = {}

        for source_group, images in split_groups.items():
            images = sorted(images)

            label_sets = [
                get_classes(ROOT / split / "labels" / f"{img.stem}.txt")
                for img in images
            ]

            if not all(x == label_sets[0] for x in label_sets):
                raise ValueError(
                    f"Label grup tidak konsisten: {source_group}"
                )

            groups[split][source_group] = {
                "images": images,
                "classes": label_sets[0]
            }

    train_keys, batch_keys = select_train_and_batch(
    groups["train"],
    TARGETS["train"],
    TARGETS["batch_new"])

    valid_keys = stratified_select(
        groups["valid"],
        TARGETS["valid"]
    )

    test_keys = stratified_select(
        groups["test"],
        TARGETS["test"]
    )

    selected = {
        "train": (groups["train"], train_keys),
        "batch_new": (groups["train"], batch_keys),
        "valid": (groups["valid"], valid_keys),
        "test": (groups["test"], test_keys)
    }

    OUT.mkdir(parents=True)

    manifest = {
        "dataset_version": "v2",
        "source": "Roboflow Universe",
        "project": "traffic-sign-indonesia-detection",
        "workspace": "putri-mawaring-wening-lwwcx",
        "version": 3,
        "random_state": SEED,
        "sampling_unit": "source_group",
        "sampling_method": "multilabel_stratification",
        "split_counts": {},
        "groups": {},
        "class_distribution": {}
    }

    used_groups = set()

    for split, (source_groups, keys) in selected.items():
        image_dir = OUT / split / "images"
        label_dir = OUT / split / "labels"

        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        class_counts = Counter()

        for key in keys:
            if key in used_groups:
                raise ValueError(f"Source group duplikat: {key}")

            used_groups.add(key)

            group = source_groups[key]
            image = random.Random(
                f"{SEED}-{split}-{key}"
            ).choice(group["images"])

            label = ROOT / image.parent.parent.name / "labels" / f"{image.stem}.txt"

            shutil.copy2(image, image_dir / image.name)
            shutil.copy2(label, label_dir / label.name)

            for cls in group["classes"]:
                class_counts[cls] += 1

        manifest["split_counts"][split] = len(keys)
        manifest["groups"][split] = keys
        manifest["class_distribution"][split] = {
            str(cls): class_counts[cls]
            for cls in range(NUM_CLASSES)
        }

    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    digest = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()

    manifest["sha256"] = digest

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("\nSAMPLING SELESAI")

    for split, count in manifest["split_counts"].items():
        print(f"{split}: {count}")

    print("Total:", sum(manifest["split_counts"].values()))
    print("SHA256:", digest)
    print("Lokasi:", OUT)


if __name__ == "__main__":
    main()
