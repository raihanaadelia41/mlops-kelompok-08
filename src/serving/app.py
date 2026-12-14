
import base64
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from PIL import Image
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

    try:
        image_bytes = base64.b64decode(
            request.image_base64,
            validate=True
        )

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        image_hash = hashlib.sha256(image_bytes).hexdigest()
        image_size = len(image_bytes)
        image_width, image_height = image.size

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

        write_log({
            "timestamp": timestamp,
            "input": {
                "sha256": image_hash,
                "size_bytes": image_size,
                "width": image_width,
                "height": image_height
            },
            "output": response,
            "model_name": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
            "model_version": MODEL_VERSION
        })

        return response

    except Exception as error:
        if isinstance(error, HTTPException):
            raise error

        if "image" in str(error).lower() or "base64" in str(error).lower():
            raise HTTPException(
                status_code=400,
                detail="Input gambar tidak valid"
            )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat melakukan prediksi"
        )
