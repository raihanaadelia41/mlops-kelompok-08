
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RUNS = {
    "YOLOv8n": "6385041d6e45484b841dc5fa381d197c",
    "YOLOv8s": "be55141a544445a7b559111dd774082a",
    "YOLO11n": "f5511549b92b4430ac04ae5d90fe59f2",
}

mlflow.set_tracking_uri("sqlite:///mlflow.db")

for name, run_id in RUNS.items():
    csv_path = (
        ROOT / "mlruns" / "3" / run_id /
        "artifacts" / "training_output" / "results.csv"
    )

    df = pd.read_csv(csv_path)

    with mlflow.start_run(run_id=run_id):
        for _, row in df.iterrows():
            epoch = int(row["epoch"])

            metrics = {
                "train_box_loss": float(row["train/box_loss"]),
                "train_cls_loss": float(row["train/cls_loss"]),
                "train_dfl_loss": float(row["train/dfl_loss"]),
                "val_box_loss": float(row["val/box_loss"]),
                "val_cls_loss": float(row["val/cls_loss"]),
                "val_dfl_loss": float(row["val/dfl_loss"]),
            }

            mlflow.log_metrics(metrics, step=epoch)

    print(f"{name}: {len(df)} epoch berhasil dicatat.")

print("Pencatatan metrik selesai.")
