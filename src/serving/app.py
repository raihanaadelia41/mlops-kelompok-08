
import mlflow
import pandas as pd
from flask import Flask, request, jsonify
from PIL import Image
import io

mlflow.set_tracking_uri("sqlite:///mlflow.db")

MODEL_ALIAS = "champion"
MODEL_URI = f"models:/TrafficSignDetector@{MODEL_ALIAS}"

model = mlflow.pyfunc.load_model(MODEL_URI)

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model": "TrafficSignDetector",
        "alias": MODEL_ALIAS
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "File gambar tidak ditemukan"}), 400

    file = request.files["file"]

    try:
        image = Image.open(io.BytesIO(file.read())).convert("RGB")

        predictions = model.predict(
            pd.DataFrame({"image": [image]})
        )

        return jsonify({
            "model": "TrafficSignDetector",
            "alias": MODEL_ALIAS,
            "predictions": predictions[0]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
