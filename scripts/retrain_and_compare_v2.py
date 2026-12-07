from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.validation import validate_yolo_label_lines  # noqa: E402


def validate_yolo_dataset_split(images_dir: Path, labels_dir: Path) -> Dict[str, Any]:
    """Validasi keberadaan gambar, label YOLO, dan format bounding box."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    )
    missing_labels: List[str] = []
    invalid_label_files: List[str] = []
    total_valid_boxes = 0

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels.append(img_path.name)
            continue
        lines = lbl_path.read_text(encoding="utf-8").splitlines()
        ok, box_count = validate_yolo_label_lines(lines)
        if not ok:
            invalid_label_files.append(lbl_path.name)
        else:
            total_valid_boxes += box_count

    return {
        "num_images": len(images),
        "missing_labels_count": len(missing_labels),
        "invalid_label_files_count": len(invalid_label_files),
        "total_valid_boxes": total_valid_boxes,
        "is_valid": (len(missing_labels) == 0 and len(invalid_label_files) == 0),
    }


def evaluate_model_on_val(
    model_path: Path,
    data_yaml: Path,
    sample_images: List[Path],
    imgsz: int = 640,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluasi metrik deteksi di validation set dan ukur rata-rata waktu inference."""
    model = YOLO(str(model_path))
    val_res = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    metrics = {
        "mAP50": float(val_res.box.map50),
        "mAP50-95": float(val_res.box.map),
        "Precision": float(val_res.box.mp),
        "Recall": float(val_res.box.mr),
    }

    latencies_ms: List[float] = []
    for img_path in sample_images[:30]:
        t0 = time.perf_counter()
        model.predict(
            source=str(img_path),
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    metrics["inference_time_ms"] = (
        float(np.mean(latencies_ms)) if latencies_ms else 0.0
    )
    return metrics


def decide_promotion(
    v1: Dict[str, float],
    v2: Dict[str, float],
    min_map50_delta: float = -0.01,
    min_map50_95: float = 0.50,
    max_recall_drop: float = 0.02,
    max_latency_increase_pct: float = 25.0,
) -> Tuple[bool, List[str]]:
    """Tentukan apakah v2 layak dipromosikan menggantikan alias champion."""
    reasons: List[str] = []

    map50_delta = v2["mAP50"] - v1["mAP50"]
    if map50_delta < min_map50_delta:
        reasons.append(
            f"mAP50 v2 ({v2['mAP50']:.4f}) lebih rendah dari batas delta "
            f"({min_map50_delta:+.4f}) dibanding v1 ({v1['mAP50']:.4f})"
        )

    if v2["mAP50-95"] < min_map50_95:
        reasons.append(
            f"mAP50-95 v2 ({v2['mAP50-95']:.4f}) di bawah ambang minimum ({min_map50_95:.4f})"
        )

    recall_drop = v1["Recall"] - v2["Recall"]
    if recall_drop > max_recall_drop:
        reasons.append(
            f"Recall v2 turun {recall_drop:.4f} (> {max_recall_drop:.4f}): "
            f"v1={v1['Recall']:.4f} -> v2={v2['Recall']:.4f}"
        )

    if v1["inference_time_ms"] > 0:
        lat_inc_pct = (
            (v2["inference_time_ms"] - v1["inference_time_ms"]) / v1["inference_time_ms"]
        ) * 100.0
        if lat_inc_pct > max_latency_increase_pct:
            reasons.append(
                f"Waktu inference v2 naik {lat_inc_pct:.1f}% (> {max_latency_increase_pct:.1f}%): "
                f"v1={v1['inference_time_ms']:.2f} ms -> v2={v2['inference_time_ms']:.2f} ms"
            )

    promote = len(reasons) == 0
    return promote, reasons


def try_update_mlflow_champion_alias(
    tracking_uri: str | None,
    registered_model_name: str,
    promote_v2: bool,
    v2_version: str | None,
) -> str:
    """Perbarui alias 'champion' di MLflow Model Registry jika v2 lolos kriteria."""
    if not promote_v2 or not v2_version:
        return "Alias 'champion' dipertahankan pada model v1."
    try:
        import mlflow

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(
            name=registered_model_name,
            alias="champion",
            version=str(v2_version),
        )
        return (
            f"Alias 'champion' pada '{registered_model_name}' "
            f"dipindahkan ke versi {v2_version}."
        )
    except Exception as exc:
        return f"Promosi v2 lolos kriteria, tetapi update MLflow dilewati/gagal: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validasi data baru, latih ulang YOLOv11 (v2), evaluasi v1 vs v2, dan promosi."
    )
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--val-labels", type=Path, required=True)
    parser.add_argument("--v1-weights", type=Path, required=True)
    parser.add_argument("--v2-base-weights", type=str, default="yolo11n.pt")
    parser.add_argument("--v2-weights-out", type=Path, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--project-dir", type=Path, default=Path("runs/retrain"))
    parser.add_argument("--run-name", type=str, default="yolov11_v2")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/retraining"))
    parser.add_argument("--mlflow-uri", type=str, default=None)
    parser.add_argument("--mlflow-model-name", type=str, default="traffic-sign-detector")
    parser.add_argument("--v2-version", type=str, default=None)
    args = parser.parse_args()

    train_val = validate_yolo_dataset_split(args.train_images, args.train_labels)
    val_val = validate_yolo_dataset_split(args.val_images, args.val_labels)
    if not train_val["is_valid"] or not val_val["is_valid"]:
        raise ValueError(
            f"Validasi dataset gagal: train={train_val}, val={val_val}"
        )

    if args.skip_train and args.v2_weights_out and args.v2_weights_out.exists():
        v2_weights = args.v2_weights_out
    else:
        trainer = YOLO(args.v2_base_weights)
        trainer.train(
            data=str(args.data_yaml),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project=str(args.project_dir),
            name=args.run_name,
            exist_ok=True,
        )
        candidate = args.project_dir / args.run_name / "weights" / "best.pt"
        v2_weights = args.v2_weights_out or candidate

    val_imgs = sorted(
        [p for p in args.val_images.iterdir() if p.is_file()]
    )
    v1_metrics = evaluate_model_on_val(
        args.v1_weights, args.data_yaml, val_imgs, imgsz=args.imgsz, device=args.device
    )
    v2_metrics = evaluate_model_on_val(
        v2_weights, args.data_yaml, val_imgs, imgsz=args.imgsz, device=args.device
    )

    promote_v2, reasons = decide_promotion(v1_metrics, v2_metrics)
    mlflow_status = try_update_mlflow_champion_alias(
        tracking_uri=args.mlflow_uri,
        registered_model_name=args.mlflow_model_name,
        promote_v2=promote_v2,
        v2_version=args.v2_version,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_validation": {"train": train_val, "val": val_val},
        "v1_weights": str(args.v1_weights),
        "v2_weights": str(v2_weights),
        "comparison": {"v1": v1_metrics, "v2": v2_metrics},
        "promote_v2_to_champion": promote_v2,
        "decision_reasons": reasons,
        "registry_action": mlflow_status,
    }
    (args.out_dir / "v1_vs_v2_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    decision_label = "PROMOTE V2" if promote_v2 else "KEEP V1"
    v1_lat = v1_metrics["inference_time_ms"]
    v2_lat = v2_metrics["inference_time_ms"]
    md_lines = [
        "# Perbandingan Model v1 vs v2 (Re-development)",
        "",
        f"- **Waktu (UTC):** `{summary['generated_at_utc']}`",
        f"- **Keputusan Promosi `v2` ke `champion`:** `{decision_label}`",
        f"- **Status Registry:** {mlflow_status}",
        "",
        "| Metrik | v1 | v2 |",
        "| :--- | :---: | :---: |",
        f"| mAP50 | `{v1_metrics['mAP50']:.4f}` | `{v2_metrics['mAP50']:.4f}` |",
        f"| mAP50-95 | `{v1_metrics['mAP50-95']:.4f}` | `{v2_metrics['mAP50-95']:.4f}` |",
        f"| Precision | `{v1_metrics['Precision']:.4f}` | `{v2_metrics['Precision']:.4f}` |",
        f"| Recall | `{v1_metrics['Recall']:.4f}` | `{v2_metrics['Recall']:.4f}` |",
        f"| Waktu inference (ms) | `{v1_lat:.2f}` | `{v2_lat:.2f}` |",
        "",
        "## Catatan Keputusan",
        "",
    ]
    if reasons:
        for r in reasons:
            md_lines.append(f"- {r}")
    else:
        md_lines.append("- Semua kriteria promosi terpenuhi; `v2` layak menjadi `champion`.")

    (args.out_dir / "v1_vs_v2_comparison.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
