from sklearn.datasets import load_iris
import pandas as pd

from src.logging.logger import get_logger

logger = get_logger(__name__)

def load_data() -> pd.DataFrame:
    # Loading dataset and return dataframe
    logger.info("Loading iris dataset")
    
    iris = load_iris(as_frame=True)
    df  = iris.frame
    logger.info(f"Dataset is loaded successfully with shape {df.shape}")

    return df

