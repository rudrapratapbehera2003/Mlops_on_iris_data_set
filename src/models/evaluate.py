from sklearn.metrics import accuracy_score,precision_score, recall_score, f1_score
from src.logging.logger import get_logger

logger = get_logger(__name__)

def evaluate_model(model,X_test,y_test,model_name) -> dict:

    logger.info(f"Evaluating {model_name} model")

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test,predictions)
    precision = precision_score(y_test,predictions,average="weighted")
    recall = recall_score(y_test,predictions,average="weighted")
    f1_score_val = f1_score(y_test,predictions,average="weighted")


    metrics = {
        "Accuracy": accuracy,
        "Precision":precision,
        "Recall": recall,
        "F1_score": f1_score_val
    }
    
    logger.info(f"{model_name}'s Model Accuracy:{accuracy: 4f}")

    return metrics