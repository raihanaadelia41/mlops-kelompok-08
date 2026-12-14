
import base64
import binascii
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

MODEL_NAME = "TrafficSignDetector"
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_PATH = os.getenv("MODEL_PATH", "models/champion/best.pt")
LOG_PATH = Path(os.getenv("LOG_PATH", "logs/predictions.jsonl"))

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


def log_request(timestamp, status, input_data=None, output=None, error=None, status_code=None):
    write_log({
        "timestamp": timestamp,
        "status": status,
        "status_code": status_code,
        "input": input_data,
        "output": output,
        "error": error,
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": MODEL_VERSION
    })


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


@app.post("/predict")
def predict(request: PredictionRequest):
    timestamp = datetime.now(timezone.utc).isoformat()
    image_hash = None

    try:
        image_bytes = base64.b64decode(
            request.image_base64,
            validate=True
        )

        image_hash = hashlib.sha256(image_bytes).hexdigest()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        input_data = {
            "sha256": image_hash,
            "size_bytes": len(image_bytes),
            "width": image.width,
            "height": image.height
        }

        results = model.predict(image, verbose=False)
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

        response = {
            "model_name": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "model_version": MODEL_VERSION,
            "detections": detections,
            "total_detections": len(detections)
        }

        log_request(
            timestamp=timestamp,
            status="success",
            status_code=200,
            input_data=input_data,
            output=response
        )

        return response

    except (binascii.Error, UnidentifiedImageError, OSError, ValueError):
        log_request(
            timestamp=timestamp,
            status="failed",
            status_code=400,
            input_data={"sha256": image_hash},
            error="Input gambar tidak valid"
        )

        raise HTTPException(
            status_code=400,
            detail="Input gambar tidak valid"
        )

    except Exception:
        log_request(
            timestamp=timestamp,
            status="failed",
            status_code=500,
            input_data={"sha256": image_hash},
            error="Terjadi kesalahan saat prediksi"
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat melakukan prediksi"
        )
