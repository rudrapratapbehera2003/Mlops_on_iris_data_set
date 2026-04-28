from sklearn.linear_model import LogisticRegression
from src.logging.logger import get_logger

logger = get_logger(__name__)

def train_model(model,X_train,y_train,model_name):
    # Training LogisticRegression model
    logger.info(f"Starting training {model_name} model")
    model.fit(X_train,y_train)

    logger.info(f"{model_name} model training is completed")

    return model

