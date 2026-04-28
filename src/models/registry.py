from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def get_model_registry(config):
    return {
        "logistic_regression":{
            "model": LogisticRegression(max_iter=config["logistic_regression"]["max_iter"]),
            "params": {
                "max_iter": config["logistic_regression"]["max_iter"]
        }
        },
        "random_forest":{
            "model": RandomForestClassifier(n_estimators=config["random_forest"]['n_estimators']),
            "params": {
                "n_estimators": config['random_forest']['n_estimators']
            }
        },
        "svm":{
            "model": SVC(kernel=config['svm']['kernel']),
            "params":{
                "kernel": config['svm']['kernel']
            }
        }
    }