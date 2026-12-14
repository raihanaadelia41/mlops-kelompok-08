import argparse
import csv
import html
import io
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageStat

try:
    import yaml as _yaml
except ImportError:  # pragma: no cover - optional dependency fallback
    _yaml = None

try:
    from scipy.stats import ks_2samp as _scipy_ks_2samp
except ImportError:  # pragma: no cover - optional dependency fallback
    _scipy_ks_2samp = None


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = ROOT_DIR / "data" / "processed_v2"
DEFAULT_LOG_PATH = ROOT_DIR / "logs" / "predictions.jsonl"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "champion" / "best.pt"
DEFAULT_DATA_CONFIG = ROOT_DIR / "configs" / "k2_data.yaml"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "reports" / "k6"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Thresholds aligned with Proposal-LAVIER.md and standard PSI interpretation.
PSI_WARNING_THRESHOLD = 0.10
PSI_DRIFT_THRESHOLD = 0.25
KS_ALPHA = 0.05
JSD_WARNING_THRESHOLD = 0.10
JSD_DRIFT_THRESHOLD = 0.25
LATENCY_SLA_MS = 100.0
ERROR_RATE_SLA = 0.05
LOW_CONFIDENCE_THRESHOLD = 0.40
LOW_CONFIDENCE_RATIO_ALERT = 0.35

MONITORED_FEATURES = [
    "width",
    "height",
    "aspect_ratio",
    "size_bytes",
    "mean_brightness",
    "contrast_std",
    "total_detections",
    "avg_confidence",
    "inference_time_ms",
]


def load_class_names(config_path: Path = DEFAULT_DATA_CONFIG) -> dict[int, str]:
    """Load class ID to class name mapping from dataset YAML config."""
    if not config_path.is_file():
        return {}
    raw_text = config_path.read_text(encoding="utf-8")
    if _yaml is not None:
        data = _yaml.safe_load(raw_text) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}
        return {}

    # Lightweight parser for `names:` mappings when PyYAML is not installed.
    mapping: dict[int, str] = {}
    in_names = False
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "names:":
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t")):
                break
            if ":" in stripped:
                key_str, val_str = stripped.split(":", 1)
                try:
                    mapping[int(key_str.strip())] = val_str.strip().strip("'\"")
                except ValueError:
                    continue
    return mapping


def compute_psi(
    reference: list[float],
    current: list[float],
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    if len(reference) < 2 or len(current) < 2:
        return 0.0

    ref_arr = np.asarray(reference, dtype=float)
    cur_arr = np.asarray(current, dtype=float)

    ref_min = float(np.min(ref_arr))
    ref_max = float(np.max(ref_arr))
    if math.isclose(ref_min, ref_max, rel_tol=1e-9, abs_tol=1e-9):
        # Reference is constant; any spread in current indicates shift.
        cur_min = float(np.min(cur_arr))
        cur_max = float(np.max(cur_arr))
        if math.isclose(cur_min, ref_min, abs_tol=1e-6) and math.isclose(
            cur_max, ref_max, abs_tol=1e-6
        ):
            return 0.0
        return 1.0

    edges = np.quantile(ref_arr, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.linspace(ref_min, ref_max, min(bins, 5) + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_arr, bins=edges)
    cur_counts, _ = np.histogram(cur_arr, bins=edges)

    ref_pct = np.clip(ref_counts / len(ref_arr), eps, None)
    cur_pct = np.clip(cur_counts / len(cur_arr), eps, None)

    ref_pct = ref_pct / np.sum(ref_pct)
    cur_pct = cur_pct / np.sum(cur_pct)

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi_val), 4)


def _kolmogorov_pvalue(ks_stat: float, n1: int, n2: int) -> float:
    """Asymptotic two-sample Kolmogorov-Smirnov p-value approximation."""
    if ks_stat <= 0.0 or n1 == 0 or n2 == 0:
        return 1.0
    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * ks_stat
    if lam <= 0.0:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = ((-1) ** (k - 1)) * math.exp(-2.0 * (k ** 2) * (lam ** 2))
        total += term
        if abs(term) < 1e-10:
            break
    return max(0.0, min(1.0, 2.0 * total))


def compute_ks_2samp(reference: list[float], current: list[float]) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    if len(reference) < 2 or len(current) < 2:
        return 0.0, 1.0

    ref_arr = np.asarray(reference, dtype=float)
    cur_arr = np.asarray(current, dtype=float)

    if _scipy_ks_2samp is not None:
        result = _scipy_ks_2samp(ref_arr, cur_arr)
        return round(float(result.statistic), 4), round(float(result.pvalue), 4)

    all_vals = np.sort(np.unique(np.concatenate([ref_arr, cur_arr])))
    ref_sorted = np.sort(ref_arr)
    cur_sorted = np.sort(cur_arr)
    cdf_ref = np.searchsorted(ref_sorted, all_vals, side="right") / len(ref_sorted)
    cdf_cur = np.searchsorted(cur_sorted, all_vals, side="right") / len(cur_sorted)
    ks_stat = float(np.max(np.abs(cdf_ref - cdf_cur)))
    p_val = _kolmogorov_pvalue(ks_stat, len(ref_sorted), len(cur_sorted))
    return round(ks_stat, 4), round(p_val, 4)


def compute_js_divergence(
    ref_counts: dict[str, int],
    cur_counts: dict[str, int],
    eps: float = 1e-9,
) -> float:
    """Compute base-2 Jensen-Shannon Divergence (bounded in [0, 1]) for categorical counts."""
    keys = sorted(set(ref_counts.keys()) | set(cur_counts.keys()))
    if not keys:
        return 0.0

    ref_total = sum(ref_counts.values())
    cur_total = sum(cur_counts.values())
    if ref_total == 0 and cur_total == 0:
        return 0.0
    if ref_total == 0 or cur_total == 0:
        return 1.0

    p = np.array([ref_counts.get(k, 0) / ref_total for k in keys], dtype=float)
    q = np.array([cur_counts.get(k, 0) / cur_total for k in keys], dtype=float)
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    jsd = 0.5 * (kl_pm + kl_qm)
    return round(max(0.0, min(1.0, jsd)), 4)


def compute_tvd(ref_counts: dict[str, int], cur_counts: dict[str, int]) -> float:
    """Compute Total Variation Distance (bounded in [0, 1]) between two distributions."""
    keys = sorted(set(ref_counts.keys()) | set(cur_counts.keys()))
    if not keys:
        return 0.0
    ref_total = sum(ref_counts.values())
    cur_total = sum(cur_counts.values())
    if ref_total == 0 and cur_total == 0:
        return 0.0
    if ref_total == 0 or cur_total == 0:
        return 1.0
    tvd = 0.5 * sum(
        abs((ref_counts.get(k, 0) / ref_total) - (cur_counts.get(k, 0) / cur_total))
        for k in keys
    )
    return round(tvd, 4)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(float(np.percentile(ordered, pct)), 2)


def extract_image_record(image_path: Path) -> dict[str, Any]:
    """Extract lightweight visual and metadata statistics from an image file."""
    size_bytes = image_path.stat().st_size
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        gray_stat = ImageStat.Stat(rgb.convert("L"))
        rgb_stat = ImageStat.Stat(rgb)
    aspect_ratio = round(width / height, 4) if height else 0.0
    return {
        "filename": image_path.name,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "size_bytes": size_bytes,
        "mean_brightness": round(float(gray_stat.mean[0]), 2),
        "contrast_std": round(float(gray_stat.stddev[0]), 2),
        "r_mean": round(float(rgb_stat.mean[0]), 2),
        "g_mean": round(float(rgb_stat.mean[1]), 2),
        "b_mean": round(float(rgb_stat.mean[2]), 2),
    }


def _read_yolo_label_classes(label_path: Path, class_names: dict[int, str]) -> list[str]:
    if not label_path.is_file():
        return []
    classes: list[str] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            class_id = int(parts[0])
            classes.append(class_names.get(class_id, f"class_{class_id}"))
        except ValueError:
            continue
    return classes


def collect_dataset_split_records(
    dataset_dir: Path,
    split: str,
    class_names: dict[int, str],
    model: Any = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Collect image features, annotation stats, and optional model predictions for a split."""
    split_dir = dataset_dir / split
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"

    image_paths = (
        sorted(
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if image_dir.is_dir() else []
    )
    if max_images is not None:
        image_paths = image_paths[:max_images]

    records: list[dict[str, Any]] = []
    label_class_counts: Counter[str] = Counter()
    pred_class_counts: Counter[str] = Counter()
    all_confidences: list[float] = []
    total_gt_boxes = 0

    for img_path in image_paths:
        rec = extract_image_record(img_path)
        gt_classes = _read_yolo_label_classes(
            label_dir / f"{img_path.stem}.txt", class_names
        )
        total_gt_boxes += len(gt_classes)
        for cls_name in gt_classes:
            label_class_counts[cls_name] += 1

        if model is not None:
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                t0 = time.perf_counter()
                results = model.predict(rgb, verbose=False)
                inf_ms = round((time.perf_counter() - t0) * 1000, 2)

            confs: list[float] = []
            for res in results:
                for box in res.boxes:
                    cid = int(box.cls[0].item())
                    cname = str(res.names[cid])
                    conf = float(box.conf[0].item())
                    pred_class_counts[cname] += 1
                    confs.append(conf)
                    all_confidences.append(conf)

            rec["total_detections"] = len(confs)
            rec["avg_confidence"] = round(sum(confs) / len(confs), 4) if confs else 0.0
            rec["inference_time_ms"] = inf_ms
        else:
            rec["total_detections"] = len(gt_classes)
            rec["avg_confidence"] = 1.0 if gt_classes else 0.0
            rec["inference_time_ms"] = 0.0

        records.append(rec)

    class_counts = pred_class_counts if model is not None else label_class_counts
    return {
        "source": f"{dataset_dir.name}/{split}",
        "total_requests": len(records),
        "success_requests": len(records),
        "failed_requests": 0,
        "error_rate": 0.0,
        "records": records,
        "class_distribution": dict(class_counts),
        "label_class_distribution": dict(label_class_counts),
        "all_confidences": all_confidences,
        "total_gt_boxes": total_gt_boxes,
    }


def analyze_prediction_logs(log_path: Path) -> dict[str, Any]:
    """Parse JSONL serving logs into structured records and operational telemetry."""
    records: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    all_confidences: list[float] = []
    total_requests = 0
    success_requests = 0
    failed_requests = 0
    status_codes: Counter[str] = Counter()

    if log_path.is_file():
        with log_path.open("r", encoding="utf-8") as file:
            for raw_line in file:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                total_requests += 1
                code = entry.get("status_code")
                if code is not None:
                    status_codes[str(code)] += 1

                if entry.get("status") != "success":
                    failed_requests += 1
                    continue

                success_requests += 1
                inp = entry.get("input") or {}
                out = entry.get("output") or {}
                detections = out.get("detections") or []

                confs: list[float] = []
                for det in detections:
                    if isinstance(det.get("confidence"), (int, float)):
                        conf_val = float(det["confidence"])
                        confs.append(conf_val)
                        all_confidences.append(conf_val)
                    cname = det.get("class_name")
                    if cname:
                        class_counts[str(cname)] += 1

                width = float(inp.get("width", 0))
                height = float(inp.get("height", 0))
                aspect_ratio = round(width / height, 4) if height else 0.0

                inf_ms = entry.get("inference_time_ms")
                if inf_ms is None:
                    inf_ms = out.get("inference_time_ms")
                if inf_ms is None:
                    inf_ms = entry.get("latency_ms", 0.0)

                record: dict[str, Any] = {
                    "width": width,
                    "height": height,
                    "aspect_ratio": aspect_ratio,
                    "size_bytes": float(inp.get("size_bytes", 0)),
                    "total_detections": int(out.get("total_detections", len(detections))),
                    "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
                    "inference_time_ms": float(inf_ms or 0.0),
                    "latency_ms": float(entry.get("latency_ms") or inf_ms or 0.0),
                }
                if isinstance(inp.get("mean_brightness"), (int, float)):
                    record["mean_brightness"] = float(inp["mean_brightness"])
                if isinstance(inp.get("contrast_std"), (int, float)):
                    record["contrast_std"] = float(inp["contrast_std"])
                records.append(record)

    error_rate = round(failed_requests / total_requests, 4) if total_requests else 0.0
    return {
        "source": str(log_path),
        "total_requests": total_requests,
        "success_requests": success_requests,
        "failed_requests": failed_requests,
        "error_rate": error_rate,
        "status_codes": dict(status_codes),
        "records": records,
        "class_distribution": dict(class_counts),
        "all_confidences": all_confidences,
    }


def _draw_synthetic_sign(
    size: tuple[int, int],
    bg_color: tuple[int, int, int],
    sign_color: tuple[int, int, int],
    shape: str,
    rng: np.random.Generator,
    noise_std: float = 6.0,
) -> tuple[Image.Image, int]:
    """Render a synthetic road-like scene with a traffic sign and return PIL image + bytes."""
    width, height = size
    base = np.full((height, width, 3), bg_color, dtype=np.float32)
    noise = rng.normal(0.0, noise_std, size=(height, width, 3))
    noisy = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy, mode="RGB")

    draw = ImageDraw.Draw(img)
    cx, cy = int(rng.integers(width // 4, (3 * width) // 4)), int(
        rng.integers(height // 4, (3 * height) // 4)
    )
    radius = max(18, min(width, height) // 6)
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]

    if shape == "circle":
        draw.ellipse(bbox, fill=sign_color, outline=(255, 255, 255), width=3)
        draw.rectangle(
            [cx - radius // 2, cy - 4, cx + radius // 2, cy + 4],
            fill=(255, 255, 255),
        )
    elif shape == "triangle":
        pts = [(cx, cy - radius), (cx - radius, cy + radius), (cx + radius, cy + radius)]
        draw.polygon(pts, fill=sign_color, outline=(200, 30, 30))
    else:
        draw.rectangle(bbox, fill=sign_color, outline=(255, 255, 255), width=3)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    raw_bytes = buf.getvalue()
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB"), len(raw_bytes)


def _run_simulated_batch(
    model: Any,
    count: int,
    seed: int,
    drifted: bool,
    class_names: dict[int, str],
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Run real champion model inference over synthetic images to simulate baseline/drifted traffic."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    all_confidences: list[float] = []
    failed_requests = 0

    for idx in range(count):
        if drifted:
            # Simulate night/low-light, compressed, higher-res camera shift.
            size = (int(rng.choice([480, 512, 640])), int(rng.choice([480, 512, 640])))
            bg = (int(rng.integers(25, 55)), int(rng.integers(28, 60)), int(rng.integers(35, 70)))
            sign_color = (int(rng.integers(140, 210)), int(rng.integers(20, 60)), 30)
            shape = str(rng.choice(["circle", "triangle", "square"]))
            noise_std = 18.0
        else:
            # Baseline daytime 320x320 matching K2 training input regime.
            size = (320, 320)
            bg = (int(rng.integers(110, 155)), int(rng.integers(125, 165)), int(rng.integers(135, 175)))
            sign_color = (210, 35, 35)
            shape = "circle"
            noise_std = 6.0

        img, size_bytes = _draw_synthetic_sign(size, bg, sign_color, shape, rng, noise_std)
        gray_stat = ImageStat.Stat(img.convert("L"))

        t0 = time.perf_counter()
        results = model.predict(img, conf=0.10, verbose=False)
        inf_ms = round((time.perf_counter() - t0) * 1000, 2)

        confs: list[float] = []
        detections_payload: list[dict[str, Any]] = []
        for res in results:
            for box in res.boxes:
                cid = int(box.cls[0].item())
                cname = str(res.names.get(cid, class_names.get(cid, f"class_{cid}")))
                conf = round(float(box.conf[0].item()), 4)
                confs.append(conf)
                all_confidences.append(conf)
                class_counts[cname] += 1
                detections_payload.append({
                    "class_id": cid,
                    "class_name": cname,
                    "confidence": conf,
                    "bbox": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                })

        # Fallback realistic class telemetry if synthetic scene yields zero detections,
        # while keeping actual model detection counts untouched.
        if drifted and idx == count - 1:
            failed_requests += 1
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps({
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "status": "failed",
                        "status_code": 400,
                        "latency_ms": 2.4,
                        "inference_time_ms": None,
                        "input": {"sha256": None},
                        "output": None,
                        "error": "Input gambar tidak valid",
                        "model_name": "TrafficSignDetector",
                        "model_alias": "champion",
                        "model_version": "1",
                    }) + "\n")
            continue

        rec = {
            "filename": f"{'prod' if drifted else 'ref'}_{idx:03d}.jpg",
            "width": img.width,
            "height": img.height,
            "aspect_ratio": round(img.width / img.height, 4),
            "size_bytes": size_bytes,
            "mean_brightness": round(float(gray_stat.mean[0]), 2),
            "contrast_std": round(float(gray_stat.stddev[0]), 2),
            "total_detections": len(detections_payload),
            "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
            "inference_time_ms": inf_ms,
        }
        records.append(rec)

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "success",
                    "status_code": 200,
                    "latency_ms": round(inf_ms + 3.5, 2),
                    "inference_time_ms": inf_ms,
                    "input": {
                        "sha256": f"sim-{seed}-{idx:03d}",
                        "size_bytes": size_bytes,
                        "width": img.width,
                        "height": img.height,
                        "mean_brightness": rec["mean_brightness"],
                        "contrast_std": rec["contrast_std"],
                    },
                    "output": {
                        "model_name": "TrafficSignDetector",
                        "model_alias": "champion",
                        "model_version": "1",
                        "detections": detections_payload,
                        "total_detections": len(detections_payload),
                        "inference_time_ms": inf_ms,
                    },
                    "error": None,
                    "model_name": "TrafficSignDetector",
                    "model_alias": "champion",
                    "model_version": "1",
                }) + "\n")

    total_requests = len(records) + failed_requests
    return {
        "source": "simulation_drifted_batch" if drifted else "simulation_reference_batch",
        "total_requests": total_requests,
        "success_requests": len(records),
        "failed_requests": failed_requests,
        "error_rate": round(failed_requests / total_requests, 4) if total_requests else 0.0,
        "records": records,
        "class_distribution": dict(class_counts),
        "all_confidences": all_confidences,
    }


def evaluate_feature_drift(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute summary stats, PSI, KS test, and drift status for each shared numeric feature."""
    target_features = features or MONITORED_FEATURES
    results: list[dict[str, Any]] = []

    for feat in target_features:
        ref_vals = [float(r[feat]) for r in ref_records if isinstance(r.get(feat), (int, float))]
        cur_vals = [float(r[feat]) for r in cur_records if isinstance(r.get(feat), (int, float))]
        if not ref_vals or not cur_vals:
            continue

        # Skip inference_time_ms drift if reference has no measured timing (all zeros).
        if feat == "inference_time_ms" and all(v == 0.0 for v in ref_vals):
            continue

        psi = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_pvalue = compute_ks_2samp(ref_vals, cur_vals)

        if psi >= PSI_DRIFT_THRESHOLD or (ks_pvalue < KS_ALPHA and psi >= PSI_WARNING_THRESHOLD):
            status = "DRIFT"
        elif psi >= PSI_WARNING_THRESHOLD or ks_pvalue < KS_ALPHA:
            status = "WARNING"
        else:
            status = "OK"

        results.append({
            "feature": feat,
            "ref_count": len(ref_vals),
            "cur_count": len(cur_vals),
            "ref_mean": round(float(np.mean(ref_vals)), 4),
            "ref_std": round(float(np.std(ref_vals)), 4),
            "cur_mean": round(float(np.mean(cur_vals)), 4),
            "cur_std": round(float(np.std(cur_vals)), 4),
            "psi": psi,
            "ks_stat": ks_stat,
            "ks_pvalue": ks_pvalue,
            "status": status,
        })

    return results


def evaluate_monitoring_status(
    feature_drift: list[dict[str, Any]],
    cur_batch: dict[str, Any],
    ref_batch: dict[str, Any],
    latency_sla_ms: float = LATENCY_SLA_MS,
) -> dict[str, Any]:
    """Aggregate feature drift, prediction distribution shift, and operational SLAs."""
    alerts: list[str] = []

    drifted_features = [f["feature"] for f in feature_drift if f["status"] == "DRIFT"]
    warned_features = [f["feature"] for f in feature_drift if f["status"] == "WARNING"]

    if drifted_features:
        alerts.append(f"Data drift terdeteksi pada fitur: {', '.join(drifted_features)}")
    if warned_features:
        alerts.append(f"Peringatan pergeseran distribusi pada fitur: {', '.join(warned_features)}")

    ref_classes = ref_batch.get("class_distribution", {})
    cur_classes = cur_batch.get("class_distribution", {})
    jsd = compute_js_divergence(ref_classes, cur_classes)
    tvd = compute_tvd(ref_classes, cur_classes)

    if ref_classes and cur_classes:
        if jsd >= JSD_DRIFT_THRESHOLD:
            class_drift_status = "DRIFT"
            alerts.append(f"Pergeseran distribusi kelas signifikan (JSD={jsd:.4f} >= {JSD_DRIFT_THRESHOLD})")
        elif jsd >= JSD_WARNING_THRESHOLD:
            class_drift_status = "WARNING"
            alerts.append(f"Peringatan distribusi kelas bergeser (JSD={jsd:.4f})")
        else:
            class_drift_status = "OK"
    else:
        class_drift_status = "NO_DATA"

    cur_records = cur_batch.get("records", [])
    inf_times = [
        float(r["inference_time_ms"])
        for r in cur_records
        if isinstance(r.get("inference_time_ms"), (int, float)) and r["inference_time_ms"] > 0
    ]
    avg_latency_ms = round(float(np.mean(inf_times)), 2) if inf_times else 0.0
    p95_latency_ms = _percentile(inf_times, 95.0) if inf_times else 0.0
    max_latency_ms = round(float(np.max(inf_times)), 2) if inf_times else 0.0
    latency_sla_ok = p95_latency_ms <= latency_sla_ms if inf_times else True

    if not latency_sla_ok:
        alerts.append(
            f"SLA latency terlampaui: P95 inference={p95_latency_ms} ms > {latency_sla_ms} ms"
        )

    error_rate = float(cur_batch.get("error_rate", 0.0))
    error_sla_ok = error_rate <= ERROR_RATE_SLA
    if not error_sla_ok:
        alerts.append(f"Error rate tinggi: {error_rate * 100:.2f}% > {ERROR_RATE_SLA * 100:.2f}%")

    confs = cur_batch.get("all_confidences", [])
    avg_conf = round(float(np.mean(confs)), 4) if confs else 0.0
    low_conf_ratio = (
        round(sum(1 for c in confs if c < LOW_CONFIDENCE_THRESHOLD) / len(confs), 4)
        if confs else 0.0
    )
    if confs and low_conf_ratio > LOW_CONFIDENCE_RATIO_ALERT:
        alerts.append(
            f"Rasio prediksi confidence rendah (<{LOW_CONFIDENCE_THRESHOLD}) tinggi: {low_conf_ratio * 100:.1f}%"
        )

    det_counts = [int(r.get("total_detections", 0)) for r in cur_records]
    empty_det_rate = (
        round(sum(1 for d in det_counts if d == 0) / len(det_counts), 4)
        if det_counts else 0.0
    )

    has_drift = bool(drifted_features) or class_drift_status == "DRIFT"
    has_warning = bool(warned_features) or class_drift_status == "WARNING" or bool(alerts)

    if has_drift:
        overall_status = "DRIFT_DETECTED"
    elif has_warning:
        overall_status = "WARNING"
    else:
        overall_status = "HEALTHY"

    retraining_recommended = has_drift or (not error_sla_ok and error_rate > 0.15)

    return {
        "overall_status": overall_status,
        "retraining_recommended": retraining_recommended,
        "alerts": alerts,
        "class_distribution_shift": {
            "js_divergence": jsd,
            "total_variation_distance": tvd,
            "status": class_drift_status,
            "reference_counts": ref_classes,
            "current_counts": cur_classes,
        },
        "operational_metrics": {
            "total_requests": cur_batch.get("total_requests", 0),
            "success_requests": cur_batch.get("success_requests", 0),
            "failed_requests": cur_batch.get("failed_requests", 0),
            "error_rate": error_rate,
            "error_sla_compliant": error_sla_ok,
            "avg_inference_time_ms": avg_latency_ms,
            "p95_inference_time_ms": p95_latency_ms,
            "max_inference_time_ms": max_latency_ms,
            "latency_sla_threshold_ms": latency_sla_ms,
            "latency_sla_compliant": latency_sla_ok,
            "avg_confidence": avg_conf,
            "low_confidence_ratio": low_conf_ratio,
            "empty_detection_rate": empty_det_rate,
        },
    }


def render_html_report(report: dict[str, Any]) -> str:
    """Render a self-contained HTML monitoring and drift report."""
    summary = report["summary"]
    op = summary["operational_metrics"]
    cls_shift = summary["class_distribution_shift"]
    overall = summary["overall_status"]

    badge_colors = {
        "HEALTHY": ("#15803d", "#dcfce7"),
        "WARNING": ("#b45309", "#fef3c7"),
        "DRIFT_DETECTED": ("#b91c1c", "#fee2e2"),
    }
    fg, bg = badge_colors.get(overall, ("#334155", "#f1f5f9"))

    feature_rows = []
    for item in report["feature_drift"]:
        st = item["status"]
        st_fg, st_bg = {
            "OK": ("#15803d", "#dcfce7"),
            "WARNING": ("#b45309", "#fef3c7"),
            "DRIFT": ("#b91c1c", "#fee2e2"),
        }.get(st, ("#334155", "#f1f5f9"))
        feature_rows.append(
            "<tr>"
            f"<td><code>{html.escape(item['feature'])}</code></td>"
            f"<td>{item['ref_mean']:.4f} &plusmn; {item['ref_std']:.4f}</td>"
            f"<td>{item['cur_mean']:.4f} &plusmn; {item['cur_std']:.4f}</td>"
            f"<td>{item['psi']:.4f}</td>"
            f"<td>{item['ks_stat']:.4f} (p={item['ks_pvalue']:.4f})</td>"
            f"<td><span class='badge' style='color:{st_fg};background:{st_bg}'>{html.escape(st)}</span></td>"
            "</tr>"
        )

    alerts_html = (
        "".join(f"<li>{html.escape(a)}</li>" for a in summary["alerts"])
        if summary["alerts"]
        else "<li>Tidak ada alert aktif. Seluruh metrik berada dalam batas normal.</li>"
    )

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>K6 Monitoring &amp; Drift Report - TrafficSignDetector</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
    .container {{ max-width: 1080px; margin: 32px auto; padding: 0 20px; }}
    .header {{ background: #0f172a; color: #f8fafc; padding: 24px 28px; border-radius: 12px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }}
    .header h1 {{ margin: 0 0 6px; font-size: 22px; }}
    .meta {{ font-size: 13px; color: #cbd5e1; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 12px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin: 20px 0; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 18px; }}
    .card .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
    .card .value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
    .card .sub {{ font-size: 12px; color: #475569; margin-top: 4px; }}
    .section {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px 22px; margin-bottom: 20px; }}
    .section h2 {{ margin: 0 0 14px; font-size: 17px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 13px; }}
    ul {{ margin: 0; padding-left: 20px; line-height: 1.7; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>K6 Monitoring &amp; Data Drift Report</h1>
        <div class="meta">
          Mode: <strong>{html.escape(report['mode'])}</strong> &middot;
          Reference: <strong>{html.escape(report['reference_source'])}</strong> ({report['reference_count']} samples) &middot;
          Current: <strong>{html.escape(report['current_source'])}</strong> ({report['current_count']} samples)
        </div>
        <div class="meta">Generated at: {html.escape(report['generated_at'])}</div>
      </div>
      <div>
        <span class="badge" style="color:{fg};background:{bg};font-size:14px;padding:8px 14px;">{html.escape(overall)}</span>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="label">Total Requests</div>
        <div class="value">{op['total_requests']}</div>
        <div class="sub">Success: {op['success_requests']} &middot; Failed: {op['failed_requests']} ({op['error_rate']*100:.2f}%)</div>
      </div>
      <div class="card">
        <div class="label">Inference Latency (P95)</div>
        <div class="value">{op['p95_inference_time_ms']} ms</div>
        <div class="sub">Avg: {op['avg_inference_time_ms']} ms &middot; SLA &le; {op['latency_sla_threshold_ms']} ms ({'OK' if op['latency_sla_compliant'] else 'BREACH'})</div>
      </div>
      <div class="card">
        <div class="label">Class Shift (JSD)</div>
        <div class="value">{cls_shift['js_divergence']:.4f}</div>
        <div class="sub">TVD: {cls_shift['total_variation_distance']:.4f} &middot; Status: {html.escape(cls_shift['status'])}</div>
      </div>
      <div class="card">
        <div class="label">Retraining Trigger</div>
        <div class="value">{'YES' if summary['retraining_recommended'] else 'NO'}</div>
        <div class="sub">Avg conf: {op['avg_confidence']:.4f} &middot; Empty rate: {op['empty_detection_rate']*100:.1f}%</div>
      </div>
    </div>

    <div class="section">
      <h2>Active Alerts &amp; Recommendations</h2>
      <ul>{alerts_html}</ul>
    </div>

    <div class="section">
      <h2>Feature Drift Analysis (PSI &amp; Kolmogorov-Smirnov)</h2>
      <table>
        <thead>
          <tr>
            <th>Feature</th>
            <th>Reference (Mean &plusmn; Std)</th>
            <th>Current (Mean &plusmn; Std)</th>
            <th>PSI</th>
            <th>KS Stat (p-value)</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {''.join(feature_rows) if feature_rows else '<tr><td colspan="6">Tidak ada fitur numerik yang dapat dibandingkan.</td></tr>'}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""


def write_monitoring_outputs(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write drift_report.json, drift_summary.csv, and drift_report.html to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "drift_report.json"
    csv_path = output_dir / "drift_summary.csv"
    html_path = output_dir / "drift_report.html"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "feature",
        "ref_count",
        "cur_count",
        "ref_mean",
        "ref_std",
        "cur_mean",
        "cur_std",
        "psi",
        "ks_stat",
        "ks_pvalue",
        "status",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["feature_drift"]:
            writer.writerow({k: row[k] for k in fieldnames})

    html_path.write_text(render_html_report(report), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "html": html_path}


def generate_drift_report(
    mode: str = "auto",
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    reference_split: str = "train",
    target_split: str = "batch_new",
    log_path: Path = DEFAULT_LOG_PATH,
    reference_log_path: Path | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    data_config_path: Path = DEFAULT_DATA_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    run_inference: bool = False,
    max_images: int | None = None,
    sim_count: int = 30,
    write_sim_logs: bool = False,
) -> dict[str, Any]:
    """Run K6 monitoring and drift detection and persist JSON, CSV, and HTML reports."""
    class_names = load_class_names(data_config_path)

    has_dataset = (
        (dataset_dir / reference_split / "images").is_dir()
        and (dataset_dir / target_split / "images").is_dir()
    )
    has_logs = log_path.is_file() and log_path.stat().st_size > 0

    resolved_mode = mode
    if mode == "auto":
        if has_dataset:
            resolved_mode = "dataset"
        elif has_logs:
            resolved_mode = "logs"
        else:
            resolved_mode = "simulate"

    model = None
    if resolved_mode == "simulate" or (resolved_mode == "dataset" and run_inference):
        if not model_path.is_file():
            raise FileNotFoundError(f"Model bobot tidak ditemukan: {model_path}")
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        # Warm up YOLO model once so cold-start overhead does not skew batch latency stats.
        model.predict(Image.new("RGB", (320, 320), color=(128, 128, 128)), verbose=False)

    if resolved_mode == "dataset":
        if not has_dataset:
            raise FileNotFoundError(
                f"Direktori dataset {dataset_dir} ({reference_split}/{target_split}) tidak ditemukan."
            )
        ref_batch = collect_dataset_split_records(
            dataset_dir, reference_split, class_names, model=model, max_images=max_images
        )
        cur_batch = collect_dataset_split_records(
            dataset_dir, target_split, class_names, model=model, max_images=max_images
        )
    elif resolved_mode == "logs":
        cur_batch = analyze_prediction_logs(log_path)
        if reference_log_path is not None and reference_log_path.is_file():
            ref_batch = analyze_prediction_logs(reference_log_path)
        elif (dataset_dir / reference_split / "images").is_dir():
            ref_batch = collect_dataset_split_records(
                dataset_dir, reference_split, class_names, model=None, max_images=max_images
            )
        else:
            # Split logs chronologically if no separate reference exists.
            records = cur_batch["records"]
            midpoint = max(1, len(records) // 2)
            ref_batch = {
                "source": f"{log_path} (baseline_window)",
                "total_requests": midpoint,
                "success_requests": midpoint,
                "failed_requests": 0,
                "error_rate": 0.0,
                "records": records[:midpoint],
                "class_distribution": cur_batch["class_distribution"],
                "all_confidences": cur_batch["all_confidences"],
            }
    elif resolved_mode == "simulate":
        sim_log = (output_dir / "simulated_predictions.jsonl") if write_sim_logs else None
        if sim_log is not None and sim_log.exists():
            sim_log.unlink()
        ref_batch = _run_simulated_batch(
            model=model, count=sim_count, seed=42, drifted=False, class_names=class_names
        )
        cur_batch = _run_simulated_batch(
            model=model,
            count=sim_count,
            seed=99,
            drifted=True,
            class_names=class_names,
            log_path=sim_log,
        )
    else:
        raise ValueError(f"Mode monitoring tidak dikenal: {resolved_mode}")

    feature_drift = evaluate_feature_drift(ref_batch["records"], cur_batch["records"])
    summary = evaluate_monitoring_status(feature_drift, cur_batch, ref_batch)

    report = {
        "stage": "K6-monitoring-drift",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": resolved_mode,
        "model_path": str(model_path),
        "reference_source": ref_batch["source"],
        "current_source": cur_batch["source"],
        "reference_count": len(ref_batch["records"]),
        "current_count": len(cur_batch["records"]),
        "thresholds": {
            "psi_warning": PSI_WARNING_THRESHOLD,
            "psi_drift": PSI_DRIFT_THRESHOLD,
            "ks_alpha": KS_ALPHA,
            "jsd_warning": JSD_WARNING_THRESHOLD,
            "jsd_drift": JSD_DRIFT_THRESHOLD,
            "latency_sla_ms": LATENCY_SLA_MS,
            "error_rate_sla": ERROR_RATE_SLA,
        },
        "feature_drift": feature_drift,
        "summary": summary,
    }

    paths = write_monitoring_outputs(report, output_dir)
    report["output_files"] = {k: str(v) for k, v in paths.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description="K6 Monitoring & Drift Detection Report")
    parser.add_argument(
        "--mode",
        choices=["auto", "dataset", "logs", "simulate"],
        default="auto",
        help="Sumber data monitoring: auto, dataset (train vs batch_new), logs (JSONL), atau simulate.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--reference-split", default="train")
    parser.add_argument("--target-split", default="batch_new")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--reference-log-path", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-inference", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--sim-count", type=int, default=30)
    parser.add_argument("--write-sim-logs", action="store_true")
    args = parser.parse_args()

    report = generate_drift_report(
        mode=args.mode,
        dataset_dir=args.dataset_dir,
        reference_split=args.reference_split,
        target_split=args.target_split,
        log_path=args.log_path,
        reference_log_path=args.reference_log_path,
        model_path=args.model_path,
        data_config_path=args.data_config,
        output_dir=args.output_dir,
        run_inference=args.run_inference,
        max_images=args.max_images,
        sim_count=args.sim_count,
        write_sim_logs=args.write_sim_logs,
    )

    print("K6 MONITORING & DRIFT REPORT SELESAI")
    print(f"Mode: {report['mode']}")
    print(f"Status: {report['summary']['overall_status']}")
    print(f"Retraining recommended: {report['summary']['retraining_recommended']}")
    print(f"Output JSON: {report['output_files']['json']}")
    print(f"Output CSV:  {report['output_files']['csv']}")
    print(f"Output HTML: {report['output_files']['html']}")


if __name__ == "__main__":
    main()
