import io
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from api.model_loader import TrafficSignDetectorService
from api.schemas import HealthResponse, PredictResponse

detector_service: TrafficSignDetectorService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector_service
    detector_service = TrafficSignDetectorService()
    yield
    detector_service = None


app = FastAPI(
    title="Indonesian Traffic Sign Detection API",
    version="1.0.0",
    description="FastAPI service untuk deteksi 30 kelas rambu lalu lintas menggunakan model champion YOLOv8s.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if detector_service is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat.")
    return HealthResponse(
        status="ok",
        model_version=detector_service.model_version,
        model_loaded=True,
        num_classes=detector_service.num_classes,
        device=str(detector_service.device),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    if detector_service is None:
        raise HTTPException(status_code=503, detail="Layanan model belum siap.")

    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type and file.content_type.lower() not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Tipe file tidak didukung: {file.content_type}. Gunakan JPEG/PNG/WEBP.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    # Gambar diproses di memori saja dan tidak disimpan permanen ke disk
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400, detail="File yang diunggah bukan gambar valid."
        ) from exc

    image_rgb = np.array(pil_img)
    result = detector_service.predict_image(image_rgb)
    return PredictResponse(**result)
