from src.data.ingest import load_data
from src.features.build_features import build_features

def test_feature_engineering():
    df = load_data()

    X_train, X_test, y_train, y_test, scaler = build_features(df, test_size=0.2,random_state=42)

    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert scaler is not None