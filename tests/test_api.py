from pathlib import Path

from fastapi.testclient import TestClient
from ultralytics import YOLO

SAMPLE_IMG = Path("tests/assets/sample_sign.jpg")


def _prepare_api_env(tmp_path: Path, monkeypatch) -> None:
    repo_weights = Path("models/champion_best.pt")
    if repo_weights.exists():
        weights_file = repo_weights
    else:
        weights_file = tmp_path / "api_test_weights.pt"
        YOLO("yolov8n.pt").save(str(weights_file))

    log_file = tmp_path / "test_predictions_log.csv"
    monkeypatch.setenv("MODEL_PATH", str(weights_file))
    monkeypatch.setenv("MODEL_VERSION", "yolov8s-champion-v1")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_file))


def test_health_returns_200(tmp_path: Path, monkeypatch):
    _prepare_api_env(tmp_path, monkeypatch)
    from api.main import app

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] == "ok"
        assert payload["model_loaded"] is True
        assert "model_version" in payload


def test_predict_missing_file_returns_422(tmp_path: Path, monkeypatch):
    _prepare_api_env(tmp_path, monkeypatch)
    from api.main import app

    with TestClient(app) as client:
        resp = client.post("/predict", json={"invalid": "payload"})
        assert resp.status_code == 422


def test_predict_valid_image_returns_200(tmp_path: Path, monkeypatch):
    _prepare_api_env(tmp_path, monkeypatch)
    from api.main import app

    assert SAMPLE_IMG.exists()
    with TestClient(app) as client:
        with SAMPLE_IMG.open("rb") as f:
            resp = client.post(
                "/predict",
                files={"file": ("sample_sign.jpg", f, "image/jpeg")},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert "model_version" in body
        assert "detections" in body
        assert "num_detections" in body
