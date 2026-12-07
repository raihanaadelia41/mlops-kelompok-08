import os
from pathlib import Path

from ultralytics import YOLO

SAMPLE_IMG = Path("tests/assets/sample_sign.jpg")


def _resolve_weights(tmp_path: Path) -> Path:
    env_weights = os.getenv("MODEL_PATH", "").strip()
    if env_weights and Path(env_weights).exists():
        return Path(env_weights)

    repo_weights = Path("models/champion_best.pt")
    if repo_weights.exists():
        return repo_weights

    # Fallback ringan untuk CI runner tanpa bobot .pt ter-commit: buat bobot awal & simpan .pt
    fallback_pt = tmp_path / "ci_yolov8n.pt"
    model = YOLO("yolov8n.pt")
    model.save(str(fallback_pt))
    return fallback_pt


def test_model_prediction_output_shape_and_confidence(tmp_path: Path):
    assert SAMPLE_IMG.exists(), f"Gambar sampel tidak ditemukan: {SAMPLE_IMG}"
    weights_path = _resolve_weights(tmp_path)

    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(SAMPLE_IMG),
        imgsz=320,
        conf=0.01,
        device="cpu",
        verbose=False,
    )

    assert len(results) == 1
    res = results[0]
    assert res.boxes is not None

    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clses = res.boxes.cls.cpu().numpy()

    assert xyxy.ndim == 2 and xyxy.shape[1] == 4
    assert confs.ndim == 1 and confs.shape[0] == xyxy.shape[0]
    assert clses.ndim == 1 and clses.shape[0] == xyxy.shape[0]

    for c in confs:
        assert 0.0 <= float(c) <= 1.0
