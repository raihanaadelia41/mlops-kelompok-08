import json
from pathlib import Path

from PIL import Image

from src.monitoring.drift_report import (
    PSI_DRIFT_THRESHOLD,
    analyze_prediction_logs,
    compute_js_divergence,
    compute_ks_2samp,
    compute_psi,
    compute_tvd,
    evaluate_feature_drift,
    generate_drift_report,
)


def test_compute_psi_identical_vs_shifted():
    reference = [100.0 + (i % 20) for i in range(60)]
    same = list(reference)
    shifted = [220.0 + (i % 20) for i in range(60)]

    assert compute_psi(reference, same) < 0.05
    assert compute_psi(reference, shifted) >= PSI_DRIFT_THRESHOLD


def test_compute_ks_2samp_detects_shift():
    reference = [float(i) for i in range(50)]
    shifted = [float(i + 100) for i in range(50)]

    stat_same, p_same = compute_ks_2samp(reference, list(reference))
    stat_diff, p_diff = compute_ks_2samp(reference, shifted)

    assert stat_same == 0.0
    assert p_same == 1.0
    assert stat_diff == 1.0
    assert p_diff < 0.05


def test_categorical_divergence_metrics():
    ref_counts = {"Dilarang Parkir": 20, "SPBU": 20}
    cur_same = {"Dilarang Parkir": 20, "SPBU": 20}
    cur_shifted = {"Dilarang Parkir": 1, "Rumah Sakit": 39}

    assert compute_js_divergence(ref_counts, cur_same) == 0.0
    assert compute_tvd(ref_counts, cur_same) == 0.0
    assert compute_js_divergence(ref_counts, cur_shifted) > 0.5
    assert compute_tvd(ref_counts, cur_shifted) > 0.5


def test_analyze_prediction_logs_parses_success_and_errors(tmp_path):
    log_file = tmp_path / "predictions.jsonl"
    entries = [
        {
            "timestamp": "2026-12-14T12:00:00+00:00",
            "status": "success",
            "status_code": 200,
            "latency_ms": 45.2,
            "inference_time_ms": 38.4,
            "input": {
                "sha256": "abc",
                "size_bytes": 12000,
                "width": 320,
                "height": 320,
                "mean_brightness": 130.0,
                "contrast_std": 42.0,
            },
            "output": {
                "detections": [
                    {"class_id": 7, "class_name": "Dilarang Parkir", "confidence": 0.88}
                ],
                "total_detections": 1,
                "inference_time_ms": 38.4,
            },
        },
        {
            "timestamp": "2026-12-14T12:00:01+00:00",
            "status": "failed",
            "status_code": 400,
            "latency_ms": 2.1,
            "error": "Input gambar tidak valid",
        },
    ]
    log_file.write_text(
        "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
    )

    parsed = analyze_prediction_logs(log_file)
    assert parsed["total_requests"] == 2
    assert parsed["success_requests"] == 1
    assert parsed["failed_requests"] == 1
    assert parsed["error_rate"] == 0.5
    assert parsed["class_distribution"] == {"Dilarang Parkir": 1}
    assert parsed["records"][0]["inference_time_ms"] == 38.4


def test_evaluate_feature_drift_flags_shifted_brightness():
    ref = [{"mean_brightness": 135.0 + (i % 10), "width": 320} for i in range(30)]
    cur = [{"mean_brightness": 40.0 + (i % 10), "width": 320} for i in range(30)]

    drift_rows = evaluate_feature_drift(
        ref, cur, features=["mean_brightness", "width"]
    )
    by_name = {row["feature"]: row for row in drift_rows}

    assert by_name["mean_brightness"]["status"] == "DRIFT"
    assert by_name["width"]["status"] == "OK"


def test_generate_drift_report_dataset_mode_writes_outputs(tmp_path):
    dataset_dir = tmp_path / "processed_v2"
    for split, color, size in [
        ("train", (160, 160, 160), (320, 320)),
        ("batch_new", (30, 30, 30), (640, 640)),
    ]:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(12):
            img_path = img_dir / f"sample_{idx:02d}.jpg"
            Image.new("RGB", size, color=color).save(img_path)
            cls_id = 7 if split == "train" else 28
            (lbl_dir / f"sample_{idx:02d}.txt").write_text(
                f"{cls_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )

    out_dir = tmp_path / "reports_k6"
    report = generate_drift_report(
        mode="dataset",
        dataset_dir=dataset_dir,
        output_dir=out_dir,
        run_inference=False,
    )

    assert report["mode"] == "dataset"
    assert report["summary"]["overall_status"] == "DRIFT_DETECTED"
    assert report["summary"]["retraining_recommended"] is True
    assert Path(report["output_files"]["json"]).is_file()
    assert Path(report["output_files"]["csv"]).is_file()
    assert Path(report["output_files"]["html"]).is_file()
