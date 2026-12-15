
import csv
import json
import shutil
import subprocess
from pathlib import Path

import mlflow
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load(
    (ROOT / "configs/experiment_config.yaml").read_text(encoding="utf-8")
)

REPORT = ROOT / "reports/k7"
DATA_DIR = ROOT / "data/processed_v2"
DATA_CONFIG = ROOT / "configs/k2_data.yaml"

MODELS = ["yolov8s.pt", "yolo11n.pt"]


def get_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()


def prepare_data():
    source = yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8"))

    runtime = {
        "path": str(DATA_DIR.resolve()),
        "train": ["train/images", "batch_new/images"],
        "val": "valid/images",
        "test": "test/images",
        "nc": source["nc"],
        "names": source["names"],
    }

    target = REPORT / "runtime_data.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(runtime, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    return target


def copy_plots(source, target):
    target.mkdir(parents=True, exist_ok=True)

    for file in source.glob("*.png"):
        shutil.copy2(file, target / file.name)


def run_experiment(model_name, data_file, commit):
    name = Path(model_name).stem
    training = CONFIG["training"]

    model = YOLO(model_name)

    with mlflow.start_run(run_name=f"architecture-{name}-k7"):
        mlflow.log_params({
            "model": model_name,
            "dataset_version": "v2",
            "git_commit": commit,
            "epochs": training["epochs"],
            "image_size": training["image_size"],
            "batch_size": training["batch_size"],
            "optimizer": "auto",
            "device": training["device"],
            "seed": CONFIG["experiment"]["random_state"],
        })

        mlflow.set_tags({
            "stage": "K7",
            "run_type": "architecture_comparison_k7",
            "model_family": "YOLO",
        })

        result = model.train(
            data=str(data_file),
            epochs=training["epochs"],
            imgsz=training["image_size"],
            batch=training["batch_size"],
            device=training["device"],
            workers=training["workers"],
            patience=training["patience"],
            pretrained=training["pretrained"],
            seed=CONFIG["experiment"]["random_state"],
            project=str(REPORT / "training"),
            name=name,
            exist_ok=True,
            plots=True,
        )

        save_dir = Path(result.save_dir)
        results_csv = save_dir / "results.csv"

        with results_csv.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        last = rows[-1]

        for key, value in last.items():
            try:
                mlflow.log_metric(key.replace("/", "_").replace("(", "_").replace(")", ""), float(value))
            except (ValueError, TypeError):
                pass

        best_path = save_dir / "weights" / "best.pt"
        best_model = YOLO(str(best_path))

        validation = best_model.val(
            data=str(data_file),
            split="val",
            plots=True,
            project=str(REPORT / "validation"),
            name=name,
            exist_ok=True,
        )

        metrics = {
            "precision": float(validation.box.mp),
            "recall": float(validation.box.mr),
            "mAP50": float(validation.box.map50),
            "mAP50_95": float(validation.box.map),
        }

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(results_csv), "training_metrics")
        mlflow.log_artifact(str(best_path), "model")

        validation_dir = Path(validation.save_dir)

        mlflow.log_artifacts(str(save_dir), "training_output")
        mlflow.log_artifacts(str(validation_dir), "validation_output")

        target = REPORT / "plots" / name
        copy_plots(save_dir, target)
        copy_plots(validation_dir, target)

        metric_dir = REPORT / "metrics" / name
        metric_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(results_csv, metric_dir / "results.csv")

        summary = {
            "model": model_name,
            "dataset_version": "v2",
            "git_commit": commit,
            "metrics": metrics,
        }

        (metric_dir / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8"
        )

        print(f"\nSELESAI: {model_name}")
        print("Metrics:", metrics)


def main():
    mlflow.set_tracking_uri(CONFIG["experiment"]["tracking_uri"])
    mlflow.set_experiment(CONFIG["experiment"]["experiment_name"])

    data_file = prepare_data()
    commit = get_commit()

    for model_name in MODELS:
        run_experiment(model_name, data_file, commit)


if __name__ == "__main__":
    main()