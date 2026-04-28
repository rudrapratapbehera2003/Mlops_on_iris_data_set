import mlflow
from pathlib import Path
import yaml

def setup_mlflow(config_path:Path):
    with open(config_path,"r") as f:
        config = yaml.safe_load(f)

    mlflow.set_tracking_uri(config["tracking_uri"])
    mlflow.set_experiment(config["experiment_name"])