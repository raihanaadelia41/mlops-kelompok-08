import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from ultralytics import YOLO


class TrafficSignDetectorService:
    def __init__(self) -> None:
        self.model_path = Path(
            os.getenv("MODEL_PATH", "/app/models/champion_best.pt")
        )
        self.model_version = os.getenv(
            "MODEL_VERSION", "yolov8s-champion-v1"
        )
        self.conf_threshold = float(os.getenv("CONF_THRESHOLD", "0.25"))
        self.imgsz = int(os.getenv("IMGSZ", "640"))
        self.log_path = Path(
            os.getenv("PREDICTION_LOG_PATH", "/app/logs/predictions_log.csv")
        )

        requested_device = os.getenv("DEVICE", "auto").strip().lower()
        if requested_device == "auto":
            self.device = 0 if torch.cuda.is_available() else "cpu"
        elif requested_device == "cpu":
            self.device = "cpu"
        else:
            self.device = int(requested_device) if requested_device.isdigit() else requested_device

        assert self.model_path.exists(), (
            f"File bobot model tidak ditemukan: {self.model_path}"
        )

        self.model = YOLO(str(self.model_path))
        self.names: Dict[int, str] = {
            int(k): str(v) for k, v in self.model.names.items()
        }
        self.num_classes: int = len(self.names)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_log_header()

    def _ensure_log_header(self) -> None:
        if not self.log_path.exists():
            with self.log_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp_utc",
                    "model_version",
                    "num_detections",
                    "confidences",
                    "mean_confidence",
                    "inference_time_ms",
                ])

    def _append_prediction_log(
        self,
        num_detections: int,
        confidences: List[float],
        inference_time_ms: float,
    ) -> None:
        mean_conf = (
            round(sum(confidences) / len(confidences), 4)
            if len(confidences) > 0
            else 0.0
        )
        row = [
            datetime.now(timezone.utc).isoformat(),
            self.model_version,
            num_detections,
            json.dumps([round(c, 4) for c in confidences]),
            mean_conf,
            round(inference_time_ms, 2),
        ]
        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def predict_image(self, image_rgb: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        results = self.model.predict(
            source=image_rgb,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Dict[str, Any]] = []
        confidences: List[float] = []

        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
                    conf_val = round(float(conf), 4)
                    class_name = self.names.get(int(cls_id), f"class_{cls_id}")

                    detections.append({
                        "class_id": int(cls_id),
                        "class_name": class_name,
                        "confidence": conf_val,
                        "bbox": [x1, y1, x2, y2],
                    })
                    confidences.append(conf_val)

        self._append_prediction_log(
            num_detections=len(detections),
            confidences=confidences,
            inference_time_ms=elapsed_ms,
        )

        return {
            "model_version": self.model_version,
            "inference_time_ms": round(elapsed_ms, 2),
            "num_detections": len(detections),
            "detections": detections,
        }
