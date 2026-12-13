
import json
from pathlib import Path

import mlflow


ROOT = Path(__file__).resolve().parent
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "K1-Data-Versioning-v2"

VERSION_FILE = ROOT / "reports/k1/dataset_version.json"
VALIDATION_FILE = ROOT / "reports/k1/validation_report.json"
CSV_FILE = ROOT / "reports/k1/validation_report.csv"
CONFIG_FILE = ROOT / "configs/data_config.yaml"
MANIFEST_FILE = ROOT / "data/processed_v2/manifest.json"
DVC_FILE = ROOT / "data/processed_v2.dvc"


def main():
    version = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
    reports = json.loads(VALIDATION_FILE.read_text(encoding="utf-8"))

    if version["validation_status"] != "VALID":
        raise ValueError("Dataset belum lolos validasi.")

    if not all(r["validation_status"] == "VALID" for r in reports):
        raise ValueError("Ada subset yang belum lolos validasi.")

    if any(r["errors"] for r in reports):
        raise ValueError("Ditemukan error pada laporan validasi.")

    if not MANIFEST_FILE.exists() or not DVC_FILE.exists():
        raise FileNotFoundError("Manifest atau pointer DVC tidak ditemukan.")

    total_images = sum(r["images"] for r in reports)
    total_annotations = sum(r["annotations"] for r in reports)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="dataset-v2"):

        params = {
            "dataset_version": version["dataset_version"],
            "source": version["source"],
            "roboflow_version": version["roboflow_version"],
            "random_state": version["random_state"],
            "sampling_unit": version["sampling_unit"],
            "sampling_method": version["sampling_method"],
            "manifest_sha256": version["manifest_sha256"],
            "total_images": total_images,
            "num_classes": 30,
            "validation_status": version["validation_status"],
        }

        for report in reports:
            split = report["split"]
            params[f"{split}_images"] = report["images"]
            params[f"{split}_labels"] = report["labels"]

            mlflow.log_metric(
                f"{split}_annotations",
                report["annotations"]
            )

        for key, value in params.items():
            mlflow.log_param(key, value)

        mlflow.log_metric("total_images", total_images)
        mlflow.log_metric("total_annotations", total_annotations)
        mlflow.log_metric("validation_errors", 0)

        for filename in [
            VERSION_FILE,
            VALIDATION_FILE,
            CSV_FILE,
            CONFIG_FILE,
            MANIFEST_FILE,
            DVC_FILE,
        ]:
            mlflow.log_artifact(str(filename))

        mlflow.set_tag("stage", "K1-data-versioning")
        mlflow.set_tag("dataset_status", "validated")
        mlflow.set_tag("dvc_managed", "true")

        print("MLflow logging berhasil.")
        print("Experiment:", EXPERIMENT_NAME)
        print("Run ID:", mlflow.active_run().info.run_id)
        print("Dataset version:", version["dataset_version"])
        print("Total images:", total_images)
        print("Total annotations:", total_annotations)


if __name__ == "__main__":
    main()
