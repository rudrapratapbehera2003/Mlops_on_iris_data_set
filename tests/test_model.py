from src.data.ingest import load_data
from src.features.build_features import  build_features
from src.models.train import train_model
from src.models.evaluate import evaluate_model
from sklearn.linear_model import LogisticRegression


def test_model_training_and_evaluation():
    df = load_data()

    X_train, X_test, y_train, y_test, scaler = build_features(df, test_size=0.2,random_state=42)

    untrained_model = LogisticRegression()
    model = train_model(untrained_model,X_train, y_train,"logistic regression")
    metrics = evaluate_model(model, X_test, y_test,"logistic regression")

    assert model is not None
    assert isinstance(metrics, dict)
    assert "Accuracy" in metrics
    assert metrics["Accuracy"] > 0.5