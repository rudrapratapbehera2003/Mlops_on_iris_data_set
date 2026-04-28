import numpy as np
from pathlib import Path
from src.logging.logger import get_logger
import mlflow
from mlflow.exceptions import MlflowException


logger = get_logger(__name__)


class IrisPredictor:
    def __init__(self, model_name: str = 'IrisClassifier_logistic_regression', alias: str = None, version: str = None, model_uri: str = None):
        logger.info("Loading model from MLflow registry")

       
        if model_uri:
            uri = model_uri
        else:
            if alias:
                uri = f"models:/{model_name}@{alias}"
            elif version:
                uri = f"models:/{model_name}/{version}"
            else:
                uri = f"models:/{model_name}/Production"

        logger.info(f"Resolved model URI: {uri}")

        try:
            self.model = mlflow.sklearn.load_model(model_uri=uri)
        except MlflowException as e:
            logger.error(f"Failed to load model from MLflow: {e}")
            # Fall back to version 1 if alias doesn't exist or Production stage not found
            if alias or not version:
                logger.warning(f"Falling back to version 1...")
                fallback_uri = f"models:/{model_name}/1"
                logger.info(f"Fallback model URI: {fallback_uri}")
                try:
                    self.model = mlflow.sklearn.load_model(model_uri=fallback_uri)
                except MlflowException as fallback_error:
                    logger.error(f"Failed to load model from MLflow with fallback: {fallback_error}")
                    raise
            else:
                raise

        logger.info("Model loaded successfully")

    def predict(self, features: list):
        if getattr(self, "model", None) is None:
            raise RuntimeError("Model not loaded")

        logger.info("Starting prediction")

        data = np.array(features).reshape(1, -1)
        prediction = self.model.predict(data)[0]

        logger.info(f"Prediction completed: {prediction}")

        return prediction
