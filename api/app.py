from fastapi import FastAPI
import os
from pydantic import BaseModel
from src.inference.predict import IrisPredictor
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME") or os.getenv("MODEL")
MODEL_ALIAS = os.getenv("MODEL_ALIAS")
MODEL_VERSION = os.getenv("MODEL_VERSION")
MODEL_URI = os.getenv("MODEL_URI")


app = FastAPI(
    title="Iris Classification API",
    description="Production-ready MLOps Iris model",
    version= "1.0.0"
)

if not MODEL_NAME and not MODEL_URI:
    raise RuntimeError("Environment variable MODEL_NAME or MODEL_URI is required")

if MODEL_URI:
    predictor = IrisPredictor(model_uri=MODEL_URI)
else:

    if MODEL_ALIAS:
        model_spec = f"{MODEL_NAME}@{MODEL_ALIAS}"
    elif MODEL_VERSION:
        model_spec = f"{MODEL_NAME}/{MODEL_VERSION}"
    else:
        model_spec = f"{MODEL_NAME}/Production"

    predictor = IrisPredictor(model_name=MODEL_NAME, alias=MODEL_ALIAS, version=MODEL_VERSION, model_uri=f"models:/{model_spec}")

class IrisRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class IrisResponse(BaseModel):
    prediction: int

@app.get("/")
def health_check():
    return {"status":"healthy"}

@app.post("/predict",response_model=IrisResponse)
def predict_iris(request: IrisRequest):
    features = [request.sepal_length,request.sepal_width,request.petal_length,request.petal_width]
    prediction = predictor.predict(features)

    return {"prediction":int(prediction)}

