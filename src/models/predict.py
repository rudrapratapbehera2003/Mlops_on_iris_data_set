from src.logging.logger import get_logger

logger = get_logger(__name__)

def predict(model, X):
    # Generating prediction using trained model
    logger.info("Generating predictions")
    return model.predict(X)