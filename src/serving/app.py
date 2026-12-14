
import base64
import binascii
import hashlib
import io
import json
import math
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from PIL import Image, ImageStat, UnidentifiedImageError
_pil_image_open = Image.open
from ultralytics import YOLO

MODEL_NAME = os.getenv("MODEL_NAME", "TrafficSignDetector")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_PATH = os.getenv("MODEL_PATH", "models/champion/best.pt")
LOG_PATH = Path(os.getenv("LOG_PATH", "logs/predictions.jsonl"))
LATENCY_SLA_MS = float(os.getenv("LATENCY_SLA_MS", "100.0"))

model = YOLO(MODEL_PATH)

app = FastAPI(
    title="Traffic Sign Detection API",
    version="1.0.0"
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(
        min_length=1,
        max_length=15_000_000,
        description="Gambar dalam format Base64"
    )


def write_log(data):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")


def log_request(
    timestamp,
    status,
    input_data=None,
    output=None,
    error=None,
    status_code=None,
    latency_ms=None,
    inference_time_ms=None,
):
    write_log({
        "timestamp": timestamp,
        "status": status,
        "status_code": status_code,
        "latency_ms": latency_ms,
        "inference_time_ms": inference_time_ms,
        "input": input_data,
        "output": output,
        "error": error,
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": MODEL_VERSION
    })


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    index = (len(sorted_values) - 1) * (pct / 100.0)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return round(sorted_values[lower], 2)
    weight = index - lower
    interpolated = sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight
    return round(interpolated, 2)


def _summarize_timings(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "avg": round(sum(ordered) / len(ordered), 2),
        "p50": _percentile(ordered, 50.0),
        "p95": _percentile(ordered, 95.0),
        "max": round(ordered[-1], 2),
    }


def compute_serving_metrics(log_path: Path, latency_sla_ms: float = LATENCY_SLA_MS) -> dict:
    total_requests = 0
    success_requests = 0
    failed_requests = 0
    latencies: list[float] = []
    inference_times: list[float] = []
    confidences: list[float] = []
    detections_per_image: list[int] = []
    class_counts: Counter[str] = Counter()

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
                if entry.get("status") == "success":
                    success_requests += 1
                else:
                    failed_requests += 1

                if isinstance(entry.get("latency_ms"), (int, float)):
                    latencies.append(float(entry["latency_ms"]))
                if isinstance(entry.get("inference_time_ms"), (int, float)):
                    inference_times.append(float(entry["inference_time_ms"]))

                output = entry.get("output") or {}
                detections = output.get("detections")
                if isinstance(detections, list):
                    detections_per_image.append(len(detections))
                    for det in detections:
                        if isinstance(det.get("confidence"), (int, float)):
                            confidences.append(float(det["confidence"]))
                        class_name = det.get("class_name")
                        if class_name:
                            class_counts[str(class_name)] += 1

    latency_stats = _summarize_timings(latencies)
    inference_stats = _summarize_timings(inference_times)
    error_rate = round(failed_requests / total_requests, 4) if total_requests else 0.0
    total_detections = sum(detections_per_image)
    empty_images = sum(1 for count in detections_per_image if count == 0)

    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": MODEL_VERSION,
        "total_requests": total_requests,
        "success_requests": success_requests,
        "failed_requests": failed_requests,
        "error_rate": error_rate,
        "latency_ms": latency_stats,
        "inference_time_ms": inference_stats,
        "sla_latency_threshold_ms": latency_sla_ms,
        "sla_latency_compliant": (
            inference_stats["p95"] <= latency_sla_ms if inference_times else True
        ),
        "total_detections": total_detections,
        "avg_detections_per_image": (
            round(total_detections / len(detections_per_image), 4)
            if detections_per_image else 0.0
        ),
        "empty_detection_rate": (
            round(empty_images / len(detections_per_image), 4)
            if detections_per_image else 0.0
        ),
        "avg_confidence": (
            round(sum(confidences) / len(confidences), 4)
            if confidences else 0.0
        ),
        "class_distribution": dict(sorted(class_counts.items())),
    }


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    timestamp = datetime.now(timezone.utc).isoformat()

    log_request(
        timestamp=timestamp,
        status="failed",
        error="Input JSON tidak valid",
        status_code=422
    )

    errors = [
        {
            "loc": list(error["loc"]),
            "msg": error["msg"],
            "type": error["type"]
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={"detail": errors}
    )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": MODEL_VERSION
    }


@app.get("/metrics")
def metrics():
    return compute_serving_metrics(LOG_PATH, LATENCY_SLA_MS)


@app.post("/predict")
def predict(request: PredictionRequest):
    request_start = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    image_hash = None

    try:
        image_bytes = base64.b64decode(
            request.image_base64,
            validate=True
        )

        image_hash = hashlib.sha256(image_bytes).hexdigest()
        image = _pil_image_open(io.BytesIO(image_bytes)).convert("RGB")
        gray_stat = ImageStat.Stat(image.convert("L"))

        input_data = {
            "sha256": image_hash,
            "size_bytes": len(image_bytes),
            "width": image.width,
            "height": image.height,
            "mean_brightness": round(float(gray_stat.mean[0]), 2),
            "contrast_std": round(float(gray_stat.stddev[0]), 2),
        }

        inference_start = time.perf_counter()
        results = model.predict(image, verbose=False)
        inference_time_ms = round((time.perf_counter() - inference_start) * 1000, 2)
        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0].item())

                detections.append({
                    "class_id": class_id,
                    "class_name": result.names[class_id],
                    "confidence": round(float(box.conf[0].item()), 4),
                    "bbox": [
                        round(float(value), 2)
                        for value in box.xyxy[0].tolist()
                    ]
                })

        latency_ms = round((time.perf_counter() - request_start) * 1000, 2)

        response = {
            "model_name": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "model_version": MODEL_VERSION,
            "detections": detections,
            "total_detections": len(detections),
            "inference_time_ms": inference_time_ms,
        }

        log_request(
            timestamp=timestamp,
            status="success",
            status_code=200,
            input_data=input_data,
            output=response,
            latency_ms=latency_ms,
            inference_time_ms=inference_time_ms,
        )

        return response

    except (binascii.Error, UnidentifiedImageError, OSError, ValueError):
        latency_ms = round((time.perf_counter() - request_start) * 1000, 2)
        log_request(
            timestamp=timestamp,
            status="failed",
            status_code=400,
            input_data={"sha256": image_hash},
            error="Input gambar tidak valid",
            latency_ms=latency_ms,
        )

        raise HTTPException(
            status_code=400,
            detail="Input gambar tidak valid"
        )

    except Exception:
        latency_ms = round((time.perf_counter() - request_start) * 1000, 2)
        log_request(
            timestamp=timestamp,
            status="failed",
            status_code=500,
            input_data={"sha256": image_hash},
            error="Terjadi kesalahan saat prediksi",
            latency_ms=latency_ms,
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat melakukan prediksi"
        )
