from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageStat
from ultralytics import YOLO


@dataclass
class RetrainingRuleConfig:
    psi_threshold: float = 0.20
    max_recall_drop: float = 0.05  # 5 poin persentase = 0.05
    min_map50_95: float = 0.70


def extract_image_features(
    image_paths: List[Path], max_samples: int = 100
) -> List[Dict[str, float]]:
    """Ekstrak fitur ukuran gambar, brightness, dan contrast dari daftar gambar."""
    rows: List[Dict[str, float]] = []
    for p in image_paths[:max_samples]:
        if not p.exists():
            continue
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            gray = rgb.convert("L")
            stat = ImageStat.Stat(gray)
            brightness = float(stat.mean[0]) / 255.0
            contrast = float(stat.stddev[0]) / 255.0
            rows.append({
                "img_width": float(w),
                "img_height": float(h),
                "aspect_ratio": float(w) / float(max(h, 1)),
                "brightness": brightness,
                "contrast": contrast,
            })
    return rows


def extract_label_box_features(
    label_dir: Optional[Path], image_stems: List[str]
) -> Dict[str, List[float]]:
    """Ekstrak ukuran bounding box (luas ternormalisasi) dan jumlah objek per gambar."""
    box_areas: List[float] = []
    obj_counts: List[float] = []

    for stem in image_stems:
        lbl_path = (label_dir / f"{stem}.txt") if label_dir else None
        if lbl_path and lbl_path.exists():
            lines = [
                ln.strip()
                for ln in lbl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            obj_counts.append(float(len(lines)))
            for ln in lines:
                parts = ln.split()
                if len(parts) == 5:
                    _, _, _, bw, bh = parts
                    box_areas.append(float(bw) * float(bh))
        else:
            obj_counts.append(0.0)

    return {
        "bbox_area_norm": box_areas,
        "objects_per_image": obj_counts,
    }


def compute_psi(
    reference: List[float],
    current: List[float],
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Hitung Population Stability Index (PSI) antara distribusi referensi dan batch baru."""
    ref_arr = np.asarray(reference, dtype=float)
    cur_arr = np.asarray(current, dtype=float)
    ref_arr = ref_arr[np.isfinite(ref_arr)]
    cur_arr = cur_arr[np.isfinite(cur_arr)]

    if ref_arr.size == 0 or cur_arr.size == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.percentile(ref_arr, quantiles)
    edges = np.unique(edges)
    if edges.size < 2:
        return 0.0

    ref_hist, _ = np.histogram(ref_arr, bins=edges)
    cur_hist, _ = np.histogram(cur_arr, bins=edges)

    ref_pct = np.clip(ref_hist / max(ref_hist.sum(), 1), eps, None)
    cur_pct = np.clip(cur_hist / max(cur_hist.sum(), 1), eps, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(max(psi, 0.0))


def run_model_batch_inference(
    model_path: Path,
    image_paths: List[Path],
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Jalankan prediksi model pada batch simulasi data baru & kumpulkan statistik deteksi."""
    model = YOLO(str(model_path))
    pred_box_areas: List[float] = []
    pred_obj_counts: List[float] = []
    confidences: List[float] = []
    class_counts: Dict[str, int] = {}

    for img_path in image_paths:
        res_list = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
        )
        res = res_list[0]
        orig_h, orig_w = res.orig_shape
        boxes = res.boxes
        n_det = int(len(boxes)) if boxes is not None else 0
        pred_obj_counts.append(float(n_det))

        if boxes is not None and n_det > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clses = boxes.cls.cpu().numpy()
            names = res.names or {}

            for box, c_val, cls_val in zip(xyxy, confs, clses):
                x1, y1, x2, y2 = box
                bw_norm = max(0.0, float(x2 - x1)) / max(float(orig_w), 1.0)
                bh_norm = max(0.0, float(y2 - y1)) / max(float(orig_h), 1.0)
                pred_box_areas.append(bw_norm * bh_norm)
                confidences.append(float(c_val))
                cls_id = int(cls_val)
                label_name = f"{cls_id}:{names.get(cls_id, 'class')}"
                class_counts[label_name] = class_counts.get(label_name, 0) + 1

    return {
        "pred_bbox_area_norm": pred_box_areas,
        "pred_objects_per_image": pred_obj_counts,
        "confidences": confidences,
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "median_confidence": float(np.median(confidences)) if confidences else 0.0,
        "total_detections": int(sum(pred_obj_counts)),
        "detected_class_distribution": dict(
            sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True)
        ),
    }


def evaluate_retraining_triggers(
    psi_scores: Dict[str, float],
    config: RetrainingRuleConfig,
    baseline_recall: Optional[float] = None,
    current_recall: Optional[float] = None,
    current_map50_95: Optional[float] = None,
) -> Tuple[bool, List[str]]:
    """Evaluasi aturan pemicu retraining berdasarkan PSI, recall drop, dan mAP50-95."""
    reasons: List[str] = []

    drifted_features = {
        feat: round(score, 4)
        for feat, score in psi_scores.items()
        if score > config.psi_threshold
    }
    if drifted_features:
        reasons.append(
            f"PSI > {config.psi_threshold:.2f} terdeteksi pada fitur: {drifted_features}"
        )

    if baseline_recall is not None and current_recall is not None:
        recall_drop = baseline_recall - current_recall
        if recall_drop > config.max_recall_drop:
            reasons.append(
                f"Recall turun {recall_drop:.4f} (> {config.max_recall_drop:.2f}): "
                f"baseline={baseline_recall:.4f} -> batch_baru={current_recall:.4f}"
            )

    if current_map50_95 is not None and current_map50_95 < config.min_map50_95:
        reasons.append(
            f"mAP50-95 ({current_map50_95:.4f}) di bawah ambang minimum "
            f"({config.min_map50_95:.2f})"
        )

    return len(reasons) > 0, reasons


def try_generate_evidently_report(
    ref_records: List[Dict[str, float]],
    cur_records: List[Dict[str, float]],
    output_html: Path,
) -> Optional[str]:
    """Hasilkan laporan HTML Evidently jika pustaka evidently tersedia di lingkungan."""
    try:
        import pandas as pd
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except Exception:
        return None

    ref_df = pd.DataFrame(ref_records)
    cur_df = pd.DataFrame(cur_records)
    if ref_df.empty or cur_df.empty:
        return None

    common_cols = [c for c in ref_df.columns if c in cur_df.columns]
    if not common_cols:
        return None

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df[common_cols], current_data=cur_df[common_cols])
    output_html.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output_html))
    return str(output_html)


def build_monitoring_report(
    ref_images: List[Path],
    sim_images: List[Path],
    model_path: Optional[Path] = None,
    ref_label_dir: Optional[Path] = None,
    sim_label_dir: Optional[Path] = None,
    baseline_recall: Optional[float] = None,
    current_recall: Optional[float] = None,
    current_map50_95: Optional[float] = None,
    config: Optional[RetrainingRuleConfig] = None,
    output_dir: Path = Path("reports/monitoring"),
) -> Dict[str, Any]:
    """Susun laporan lengkap data drift, karakteristik input, performa/prediksi, dan retraining."""
    cfg = config or RetrainingRuleConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_img_feats = extract_image_features(ref_images, max_samples=len(ref_images))
    sim_img_feats = extract_image_features(sim_images, max_samples=len(sim_images))

    ref_box_feats = extract_label_box_features(
        ref_label_dir, [p.stem for p in ref_images]
    )
    sim_box_feats = extract_label_box_features(
        sim_label_dir, [p.stem for p in sim_images]
    )

    psi_scores: Dict[str, float] = {}
    for key in ["img_width", "img_height", "aspect_ratio", "brightness", "contrast"]:
        ref_vals = [r[key] for r in ref_img_feats]
        cur_vals = [r[key] for r in sim_img_feats]
        psi_scores[key] = round(compute_psi(ref_vals, cur_vals), 4)

    for key in ["bbox_area_norm", "objects_per_image"]:
        if ref_box_feats[key] and sim_box_feats[key]:
            psi_scores[key] = round(
                compute_psi(ref_box_feats[key], sim_box_feats[key]), 4
            )

    inference_summary: Optional[Dict[str, Any]] = None
    if model_path and model_path.exists() and sim_images:
        inference_summary = run_model_batch_inference(
            model_path=model_path,
            image_paths=sim_images,
        )
        if inference_summary["pred_bbox_area_norm"]:
            psi_scores["pred_bbox_area_norm"] = round(
                compute_psi(
                    ref_box_feats["bbox_area_norm"]
                    or inference_summary["pred_bbox_area_norm"],
                    inference_summary["pred_bbox_area_norm"],
                ),
                4,
            )
        if inference_summary["pred_objects_per_image"]:
            psi_scores["pred_objects_per_image"] = round(
                compute_psi(
                    ref_box_feats["objects_per_image"]
                    or inference_summary["pred_objects_per_image"],
                    inference_summary["pred_objects_per_image"],
                ),
                4,
            )

    retrain_triggered, trigger_reasons = evaluate_retraining_triggers(
        psi_scores=psi_scores,
        config=cfg,
        baseline_recall=baseline_recall,
        current_recall=current_recall,
        current_map50_95=current_map50_95,
    )

    evidently_html = try_generate_evidently_report(
        ref_img_feats, sim_img_feats, output_dir / "evidently_drift_report.html"
    )

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_context": "simulated_new_batch_not_in_training",
        "dataset_counts": {
            "reference_train_like_images": len(ref_img_feats),
            "simulated_new_batch_images": len(sim_img_feats),
        },
        "input_characteristics_summary": {
            "reference": {
                col: {
                    "mean": round(float(np.mean([r[col] for r in ref_img_feats])), 4)
                    if ref_img_feats
                    else 0.0,
                    "std": round(float(np.std([r[col] for r in ref_img_feats])), 4)
                    if ref_img_feats
                    else 0.0,
                }
                for col in ["img_width", "img_height", "brightness", "contrast"]
            },
            "simulated_batch": {
                col: {
                    "mean": round(float(np.mean([r[col] for r in sim_img_feats])), 4)
                    if sim_img_feats
                    else 0.0,
                    "std": round(float(np.std([r[col] for r in sim_img_feats])), 4)
                    if sim_img_feats
                    else 0.0,
                }
                for col in ["img_width", "img_height", "brightness", "contrast"]
            },
        },
        "psi_scores": psi_scores,
        "model_inference_on_simulated_batch": inference_summary,
        "evaluation_metrics": {
            "baseline_recall": baseline_recall,
            "current_recall": current_recall,
            "current_map50_95": current_map50_95,
        },
        "retraining_rules": asdict(cfg),
        "retraining_triggered": retrain_triggered,
        "trigger_reasons": trigger_reasons,
        "evidently_report_path": evidently_html,
    }

    json_path = output_dir / "drift_and_performance_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Laporan Monitoring, Data Drift, dan Performa Model",
        "",
        f"- **Waktu (UTC):** `{report['generated_at_utc']}`",
        "- **Jenis Data:** Simulasi batch data baru (gambar yang tidak dipakai saat "
        "*training*, bukan data produksi nyata)",
        f"- **Jumlah Gambar Referensi / Batch Simulasi:** "
        f"`{len(ref_img_feats)}` / `{len(sim_img_feats)}`",
        f"- **Status Pemicu Retraining:** "
        f"`{'TRIGGERED' if retrain_triggered else 'NOT TRIGGERED'}`",
        "",
        "## Skor PSI Karakteristik Input & Prediksi",
        "",
        "| Fitur / Metrik | PSI | Ambang | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for feat, score in psi_scores.items():
        status = "DRIFT (> ambang)" if score > cfg.psi_threshold else "OK"
        md_lines.append(f"| `{feat}` | `{score:.4f}` | `{cfg.psi_threshold:.2f}` | `{status}` |")

    if inference_summary:
        md_lines.extend([
            "",
            "## Ringkasan Prediksi Model pada Batch Simulasi",
            "",
            f"- **Total Objek Terdeteksi:** `{inference_summary['total_detections']}`",
            f"- **Rata-rata / Median Confidence:** "
            f"`{inference_summary['mean_confidence']:.4f}` / "
            f"`{inference_summary['median_confidence']:.4f}`",
            f"- **Distribusi Kelas Terdeteksi:** "
            f"`{inference_summary['detected_class_distribution']}`",
        ])

    md_lines.extend(["", "## Alasan / Status Aturan Retraining", ""])
    if trigger_reasons:
        for reason in trigger_reasons:
            md_lines.append(f"- {reason}")
    else:
        md_lines.append(
            "- Tidak ada aturan pemicu retraining yang terlewati pada batch simulasi ini."
        )

    md_path = output_dir / "drift_and_performance_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
