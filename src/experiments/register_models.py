
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from ultralytics import YOLO
from pathlib import Path

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

MODEL_NAME = "TrafficSignDetector"

MODELS = {
    "champion": {
        "run_id": "be55141a544445a7b559111dd774082a",
        "artifact_path": "model/best.pt",
    },
    "challenger": {
        "run_id": "c85c56fa25fc49c89e9ee8e53815b87b",
        "artifact_path": "weights/best.pt",
    },
}


class YOLOModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        results = self.model.predict(
            source=model_input["image"].tolist(),
            conf=0.25,
            verbose=False,
        )

        return [
            result.tojson()
            for result in results
        ]


for alias, config in MODELS.items():
    run_id = config["run_id"]
    artifact_path = config["artifact_path"]

    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path=artifact_path,
    )

    with mlflow.start_run(run_id=run_id):
        model_info = mlflow.pyfunc.log_model(
            name=f"registered_{alias}",
            python_model=YOLOModel(),
            artifacts={"weights": local_path},
            pip_requirements=[
                "mlflow==3.18.1",
                "ultralytics==8.4.236",
                "torch==2.15.0",
                "pandas",
            ],
        )

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_NAME,
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        alias,
        registered.version,
    )

    print(
        f"{alias.upper()} registered | "
        f"Version: {registered.version} | "
        f"Run ID: {run_id}"
    )

print("\nMODEL REGISTRY SELESAI")
