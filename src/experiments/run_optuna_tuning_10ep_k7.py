
import json
import shutil
import subprocess
from pathlib import Path

import mlflow
import optuna
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/k7"
DATA_DIR = ROOT / "data/processed_v2"

CONFIG = yaml.safe_load(
    (ROOT / "configs/experiment_config.yaml").read_text(encoding="utf-8")
)

DATA_CONFIG = yaml.safe_load(
    (ROOT / "configs/k2_data.yaml").read_text(encoding="utf-8")
)

VERSION = json.loads(
    (ROOT / "reports/k1/dataset_version.json").read_text(encoding="utf-8")
)

MANIFEST = json.loads(
    (DATA_DIR / "manifest.json").read_text(encoding="utf-8")
)

MODEL_NAME = "yolov8s.pt"
N_TRIALS = 3
TUNING_EPOCHS = 10

EXPERIMENT_NAME = "K2-Experiment-Tracking"
STUDY_NAME = "YOLOv8s-Hyperparameter-Tuning-10ep-K7"
PARENT_RUN_NAME = "optuna-parent-yolov8s-10ep-k7"

TRAIN_DIR = REPORT / "training" / "optuna_10ep"
VALIDATION_DIR = REPORT / "validation" / "optuna_10ep"
PLOT_DIR = REPORT / "plots" / "optuna_10ep"
METRIC_DIR = REPORT / "metrics" / "optuna_10ep"
TUNING_DIR = REPORT / "tuning" / "optuna_10ep"


def get_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()


def prepare_data():
    data = {
        "path": str(DATA_DIR.resolve()),
        "train": ["train/images", "batch_new/images"],
        "val": "valid/images",
        "test": "test/images",
        "nc": DATA_CONFIG["nc"],
        "names": DATA_CONFIG["names"],
    }

    target = REPORT / "runtime_data_optuna_10ep.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)

    target.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )

    return target


def save_artifacts(source, destination):
    destination.mkdir(parents=True, exist_ok=True)

    for file in source.glob("*.png"):
        shutil.copy2(file, destination / file.name)
        mlflow.log_artifact(str(file), artifact_path="plots")


def objective(trial, data_file, commit):
    params = {
        "lr0": trial.suggest_float("lr0", 0.0005, 0.01, log=True),
        "momentum": trial.suggest_float("momentum", 0.85, 0.97),
        "weight_decay": trial.suggest_float(
            "weight_decay", 0.0001, 0.001, log=True
        ),
        "warmup_epochs": trial.suggest_float("warmup_epochs", 0.0, 2.0),
    }

    run_name = f"optuna-10ep-trial-{trial.number + 1:02d}-k7"

    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params({
            "model": MODEL_NAME,
            "dataset_version": VERSION["dataset_version"],
            "manifest_sha256": VERSION["manifest_sha256"],
            "git_commit": commit,
            "epochs": TUNING_EPOCHS,
            "image_size": CONFIG["training"]["image_size"],
            "batch_size": CONFIG["training"]["batch_size"],
            "device": CONFIG["training"]["device"],
            "optimizer": "SGD",
            "seed": CONFIG["experiment"]["random_state"],
            "trial_number": trial.number + 1,
            **params,
        })

        mlflow.set_tags({
            "stage": "K7",
            "run_type": "optuna_trial_10ep_k7",
            "model_family": "YOLO",
        })

        model = YOLO(MODEL_NAME)

        result = model.train(
            data=str(data_file),
            epochs=TUNING_EPOCHS,
            imgsz=CONFIG["training"]["image_size"],
            batch=CONFIG["training"]["batch_size"],
            device=CONFIG["training"]["device"],
            workers=CONFIG["training"]["workers"],
            patience=TUNING_EPOCHS,
            pretrained=True,
            seed=CONFIG["experiment"]["random_state"],
            optimizer="SGD",
            lr0=params["lr0"],
            momentum=params["momentum"],
            weight_decay=params["weight_decay"],
            warmup_epochs=params["warmup_epochs"],
            project=str(TRAIN_DIR),
            name=run_name,
            exist_ok=False,
            plots=True,
            verbose=True,
        )

        save_dir = Path(result.save_dir)

        best_path = save_dir / "weights" / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {best_path}"
            )

        best_model = YOLO(str(best_path))

        validation = best_model.val(
            data=str(data_file),
            split="val",
            plots=True,
            project=str(VALIDATION_DIR),
            name=run_name,
            exist_ok=False,
        )

        metrics = {
            "precision": float(validation.box.mp),
            "recall": float(validation.box.mr),
            "mAP50": float(validation.box.map50),
            "mAP50_95": float(validation.box.map),
        }

        mlflow.log_metrics(metrics)

        results_csv = save_dir / "results.csv"
        if results_csv.exists():
            mlflow.log_artifact(
                str(results_csv),
                artifact_path="training_metrics"
            )

        trial_plot_dir = PLOT_DIR / run_name

        save_artifacts(save_dir, trial_plot_dir)
        save_artifacts(Path(validation.save_dir), trial_plot_dir)

        METRIC_DIR.mkdir(parents=True, exist_ok=True)

        summary = {
            "trial": trial.number + 1,
            "model": MODEL_NAME,
            "epochs": TUNING_EPOCHS,
            "parameters": params,
            "metrics": metrics,
            "git_commit": commit,
            "dataset_version": VERSION["dataset_version"],
            "manifest_sha256": VERSION["manifest_sha256"],
        }

        (METRIC_DIR / f"{run_name}.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8"
        )

        trial.set_user_attr("metrics", metrics)

        print(f"\n{run_name} selesai")
        print("Parameters:", params)
        print("Metrics:", metrics)

        return metrics["mAP50_95"]


def main():
    mlflow.set_tracking_uri(CONFIG["experiment"]["tracking_uri"])
    mlflow.set_experiment(EXPERIMENT_NAME)

    data_file = prepare_data()
    commit = get_commit()

    study = optuna.create_study(
        direction="maximize",
        study_name=STUDY_NAME,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    with mlflow.start_run(run_name=PARENT_RUN_NAME):
        mlflow.log_params({
            "model": MODEL_NAME,
            "dataset_version": VERSION["dataset_version"],
            "manifest_sha256": VERSION["manifest_sha256"],
            "git_commit": commit,
            "n_trials": N_TRIALS,
            "epochs_per_trial": TUNING_EPOCHS,
            "optimization_metric": "mAP50-95",
            "optimizer": "SGD",
            "study_name": STUDY_NAME,
        })

        mlflow.set_tags({
            "stage": "K7",
            "run_type": "optuna_parent_10ep_k7",
            "model_family": "YOLO",
        })

        study.optimize(
            lambda trial: objective(trial, data_file, commit),
            n_trials=N_TRIALS,
        )

        TUNING_DIR.mkdir(parents=True, exist_ok=True)

        study.trials_dataframe().to_csv(
            TUNING_DIR / "optuna_trials.csv",
            index=False
        )

        best_result = {
            "best_trial": study.best_trial.number + 1,
            "best_value_mAP50_95": study.best_value,
            "best_parameters": study.best_params,
            "completed_trials": len(study.trials),
            "epochs_per_trial": TUNING_EPOCHS,
            "study_name": STUDY_NAME,
        }

        (TUNING_DIR / "best_trial.json").write_text(
            json.dumps(best_result, indent=2),
            encoding="utf-8"
        )

        mlflow.log_artifact(str(TUNING_DIR / "optuna_trials.csv"))
        mlflow.log_artifact(str(TUNING_DIR / "best_trial.json"))
        mlflow.log_metric("best_mAP50_95", study.best_value)

        print("\nOPTUNA 10 EPOCH K7 SELESAI")
        print(json.dumps(best_result, indent=2))


if __name__ == "__main__":
    main()
