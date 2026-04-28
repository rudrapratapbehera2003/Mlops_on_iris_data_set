import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.logging.logger import get_logger

logger = get_logger(__name__)

FEATURE_COLUMNS = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)',
       'petal width (cm)']

TARGET_COLUMN = "target"

def build_features(df:pd.DataFrame,test_size:float,random_state:int):
    """
    Build features and split into train/test sets.
    Returns scaled features and labels.
    """
    logger.info("Starting feature engineering")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test,y_train, y_test = train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)
    
    preprocessor = Pipeline([("scaler",StandardScaler())])

    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)

    logger.info(f"Feature engineering completed."
                 f"Train shape:{X_train_scaled.shape},"
                 f"Test shape:{X_test_scaled.shape}")
     
    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor