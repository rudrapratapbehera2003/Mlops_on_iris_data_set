import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

def get_logger(name: str) -> logging.Logger:
    # Define a logger instances
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # prevent duplicate logs
    if logger.handlers:
        return logger
    
    console_handler = logging.StreamHandler(sys.stdout) # Explicitly sends logs to the standard output stream
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT))

    logger.addHandler(console_handler)
    logger.propagate = False

    return logger