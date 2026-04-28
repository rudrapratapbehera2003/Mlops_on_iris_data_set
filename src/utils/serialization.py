import joblib
from pathlib import Path

from src.logging.logger import get_logger

logger = get_logger(__name__)

def save_object(obj,path:Path):
    # Serializing and saving the python object
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj,path)
    logger.info(f"Object saved at:{path}") 


def load_object(path:Path):
    # Loading serialized python object
    logger.info(f"Loading object from path: {path}")
    return joblib.load(path)