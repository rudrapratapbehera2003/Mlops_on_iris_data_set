import pandas as pd
from src.logging.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)',
       'petal width (cm)', 'target']

def validate_data(df:pd.DataFrame) -> None:
    """
    Validate schema and basic quality checks.
    Raises ValueError if validation failed
    """
    logger.info("Validating dataset")

    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        logger.error(f"Missing columns:{missing_cols}")
        raise ValueError(f"Missing columns:{missing_cols}")
    
    # Checking empty dataframe
    if df.empty:
        logger.error("Dataset is empty")
        raise ValueError("Dataset is empty")
    
    # Checking null values
    null_counts = df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Null values detected:\n{null_counts}")

    logger.info("Data validation passed successfully")