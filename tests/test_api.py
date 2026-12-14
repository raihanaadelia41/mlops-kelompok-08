import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import src.serving.app as serving_app

ROOT_DIR = Path(__file__).resolve().parent.parent
client = TestClient(serving_app.app)


def _make_sample_image_base64() -> str:
    image = Image.new("RGB", (64, 64), color=(255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def test_required_project_artifacts_exist():
    required_files = [
        ROOT_DIR / "models" / "champion" / "best.pt",
        ROOT_DIR / "streamlit_app.py",
        ROOT_DIR / "Dockerfile",
        ROOT_DIR / "requirements.txt",
        ROOT_DIR / "requirements-serving.txt",
    ]
    for path in required_files:
        assert path.is_file(), f"Artefak wajib tidak ditemukan: {path}"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_name"] == "TrafficSignDetector"
    assert data["model_alias"] == "champion"
    assert "model_version" in data


def test_predict_invalid_json_returns_422(tmp_path, monkeypatch):
    monkeypatch.setattr(serving_app, "LOG_PATH", tmp_path / "predictions.jsonl")

    response = client.post("/predict", json={"wrong_field": "abc"})
    assert response.status_code == 422


def test_predict_invalid_base64_returns_400(tmp_path, monkeypatch):
    monkeypatch.setattr(serving_app, "LOG_PATH", tmp_path / "predictions.jsonl")

    response = client.post("/predict", json={"image_base64": "bukan-base64-valid!!!"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Input gambar tidak valid"


def test_predict_non_image_bytes_returns_400(tmp_path, monkeypatch):
    monkeypatch.setattr(serving_app, "LOG_PATH", tmp_path / "predictions.jsonl")

    fake_bytes = base64.b64encode(b"ini bukan file gambar").decode("utf-8")
    response = client.post("/predict", json={"image_base64": fake_bytes})
    assert response.status_code == 400


def test_predict_valid_image_returns_200(tmp_path, monkeypatch):
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(serving_app, "LOG_PATH", log_file)

    response = client.post(
        "/predict",
        json={"image_base64": _make_sample_image_base64()},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["model_name"] == "TrafficSignDetector"
    assert data["model_alias"] == "champion"
    assert isinstance(data["detections"], list)
    assert data["total_detections"] == len(data["detections"])
    assert isinstance(data["inference_time_ms"], float)
    assert data["inference_time_ms"] >= 0.0
    assert log_file.is_file()


def test_metrics_endpoint_aggregates_logs(tmp_path, monkeypatch):
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(serving_app, "LOG_PATH", log_file)

    client.post("/predict", json={"image_base64": _make_sample_image_base64()})
    client.post("/predict", json={"image_base64": "invalid-base64"})

    response = client.get("/metrics")
    assert response.status_code == 200

    metrics = response.json()
    assert metrics["status"] == "healthy"
    assert metrics["model_name"] == "TrafficSignDetector"
    assert metrics["total_requests"] == 2
    assert metrics["success_requests"] == 1
    assert metrics["failed_requests"] == 1
    assert metrics["error_rate"] == 0.5
    assert metrics["inference_time_ms"]["p95"] >= 0.0
    assert "sla_latency_compliant" in metrics