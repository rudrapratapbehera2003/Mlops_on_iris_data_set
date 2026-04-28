import mlflow
from pathlib import Path
import yaml
from sklearn.pipeline import Pipeline

from src.utils.mlflow_utils import setup_mlflow
from src.logging.logger import get_logger
from src.data.ingest import load_data
from src.data.validate import validate_data
from src.features.build_features import build_features
from src.models.train import train_model
from src.models.evaluate import evaluate_model
from src.models.registry import get_model_registry

logger = get_logger(__name__)


def load_config():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)


# Setup MLflow once
setup_mlflow(Path("src/config/mlflow.yaml"))


def run_training_pipeline():
    logger.info("===== TRAINING PIPELINE STARTED =====")

    config = load_config()

    # Start ONE parent run
    with mlflow.start_run(run_name="iris_multimodel_training"):

        # Load & validate data
        df = load_data()
        validate_data(df)

        # Feature engineering
        X_train, X_test, y_train, y_test, preprocessor = build_features(
            df,
            test_size=config["data"]["test_size"],
            random_state=config["data"]["random_state"]
        )

        # Get all models
        model_registry = get_model_registry(config["model"])

        # Train & log each model
        for model_name, model_entry in model_registry.items():
            with mlflow.start_run(run_name=model_name, nested=True):

                model = model_entry["model"]
                params = model_entry["params"]

                # Log params
                mlflow.log_param("model_name", model_name)
                mlflow.log_params(params)

                # Train
                trained_model = train_model(model, X_train, y_train,model_name)

                # Evaluate
                metrics = evaluate_model(trained_model, X_test, y_test,model_name)

                for k, v in metrics.items():
                    mlflow.log_metric(k, v)

                full_model = Pipeline([("preprocessor",preprocessor),("classifier",trained_model)])

                # Log & register model
                mlflow.sklearn.log_model(
                    full_model,
                    artifact_path="model",
                    registered_model_name=f"IrisClassifier_{model_name}"
                )

                logger.info(f"Model {model_name} logged successfully")

    logger.info("===== TRAINING PIPELINE COMPLETED =====")


if __name__ == "__main__":
    run_training_pipeline()
