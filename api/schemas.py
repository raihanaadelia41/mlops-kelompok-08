from typing import List

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_version: str = Field(..., examples=["yolov8s-champion-v1"])
    model_loaded: bool
    num_classes: int = Field(..., examples=[30])
    device: str = Field(..., examples=["cpu"])


class DetectionItem(BaseModel):
    class_id: int = Field(..., ge=0)
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: List[int] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Koordinat bounding box [x1, y1, x2, y2] dalam piksel",
    )


class PredictResponse(BaseModel):
    model_version: str
    inference_time_ms: float
    num_detections: int
    detections: List[DetectionItem]
