
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import mlflow
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "configs/experiment_config.yaml"
DATA_CONFIG = ROOT / "configs/k2_data.yaml"
MANIFEST_FILE = ROOT / "data/processed_v2/manifest.json"
VERSION_FILE = ROOT / "reports/k1/dataset_version.json"

REPORT_DIR = ROOT / "reports/k7"
PLOT_DIR = REPORT_DIR / "plots"
METRIC_DIR = REPORT_DIR / "metrics"

MODEL_NAME = "yolov8n.pt"
RUN_NAME = "baseline-yolov8n-k7"


def get_git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()


def prepare_data_config():
    config = yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))

    runtime = {
        "path": str(ROOT / "data/processed_v2"),
        "train": ["train/images", "batch_new/images"],
        "val": "valid/images",
        "test": "test/images",
        "nc": config["nc"],
        "names": config["names"],
    }

    runtime_file = REPORT_DIR / "runtime_data.yaml"
    runtime_file.parent.mkdir(parents=True, exist_ok=True)

    runtime_file.write_text(
        yaml.safe_dump(runtime, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )

    return runtime_file, manifest


def copy_artifacts(source, destination):
    destination.mkdir(parents=True, exist_ok=True)

    for file in source.rglob("*"):
        if file.is_file() and file.suffix.lower() in [".png", ".csv"]:
            target = destination / file.name
            shutil.copy2(file, target)


def main():
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    version = json.loads(VERSION_FILE.read_text(encoding="utf-8"))

    data_file, manifest = prepare_data_config()

    commit = get_git_commit()

    mlflow.set_tracking_uri(config["experiment"]["tracking_uri"])
    mlflow.set_experiment(config["experiment"]["experiment_name"])

    train_config = config["training"]

    model = YOLO(MODEL_NAME)

    with mlflow.start_run(run_name=RUN_NAME):

        mlflow.log_params({
            "model": MODEL_NAME,
            "dataset_version": version["dataset_version"],
            "manifest_sha256": version["manifest_sha256"],
            "git_commit": commit,
            "random_state": config["experiment"]["random_state"],
            "epochs": train_config["epochs"],
            "image_size": train_config["image_size"],
            "batch_size": train_config["batch_size"],
            "device": train_config["device"],
            "pretrained": train_config["pretrained"],
            "optimizer": "auto",
            "num_classes": 30,
        })

        mlflow.set_tags({
            "stage": "K7",
            "model_family": "YOLO",
            "dataset_status": "v2",
            "run_type": "baseline_k7",
        })

        results = model.train(
            data=str(data_file),
            epochs=train_config["epochs"],
            imgsz=train_config["image_size"],
            batch=train_config["batch_size"],
            device=train_config["device"],
            workers=train_config["workers"],
            patience=train_config["patience"],
            pretrained=train_config["pretrained"],
            seed=config["experiment"]["random_state"],
            project=str(REPORT_DIR / "training"),
            name=RUN_NAME,
            exist_ok=True,
            plots=True,
            verbose=True,
        )

        save_dir = Path(results.save_dir)
        csv_file = save_dir / "results.csv"

        if not csv_file.exists():
            raise FileNotFoundError("results.csv tidak ditemukan.")

        with csv_file.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        if not rows:
            raise ValueError("Hasil training kosong.")

        last = rows[-1]

        for key, value in last.items():
            try:
                metric = float(value)
                if metric == metric:
                    safe_key = re.sub(r"[^a-zA-Z0-9_]+", "_", key)
                    mlflow.log_metric(safe_key, metric)
            except (ValueError, TypeError):
                continue

        best_model = save_dir / "weights" / "best.pt"

        if not best_model.exists():
            raise FileNotFoundError("best.pt tidak ditemukan.")

        best = YOLO(str(best_model))

        validation = best.val(
            data=str(data_file),
            split="val",
            plots=True,
            project=str(REPORT_DIR / "validation"),
            name=RUN_NAME,
            exist_ok=True,
        )

        metrics = {
            "precision": float(validation.box.mp),
            "recall": float(validation.box.mr),
            "mAP50": float(validation.box.map50),
            "mAP50_95": float(validation.box.map),
        }

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(str(csv_file), artifact_path="training_metrics")
        mlflow.log_artifact(str(best_model), artifact_path="model")

        mlflow.log_artifact(str(CONFIG_FILE), artifact_path="configs")
        mlflow.log_artifact(str(DATA_CONFIG), artifact_path="configs")
        mlflow.log_artifact(str(data_file), artifact_path="configs")

        mlflow.log_dict(manifest, "dataset_manifest.json")
        mlflow.log_dict(version, "dataset_version.json")

        validation_dir = Path(validation.save_dir)

        if save_dir.exists():
            mlflow.log_artifacts(str(save_dir), artifact_path="training_output")

        if validation_dir.exists():
            mlflow.log_artifacts(
                str(validation_dir),
                artifact_path="validation_output"
            )

        plot_target = PLOT_DIR / "baseline"
        copy_artifacts(save_dir, plot_target)
        copy_artifacts(validation_dir, plot_target)

        metric_target = METRIC_DIR / "baseline"
        metric_target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(csv_file, metric_target / "results.csv")

        summary = {
            "run_name": RUN_NAME,
            "model": MODEL_NAME,
            "dataset_version": version["dataset_version"],
            "git_commit": commit,
            "metrics": metrics,
            "training_directory": str(save_dir.relative_to(ROOT)),
        }

        (metric_target / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8"
        )

        print("\nBASELINE K7 SELESAI")
        print("Model:", MODEL_NAME)
        print("Run ID:", mlflow.active_run().info.run_id)
        print("Metrics:", metrics)
        print("Output:", save_dir)


if __name__ == "__main__":
    main()
