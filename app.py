from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API", version="0.1.0")

# Chargement du modele au demarrage
model = load_model(MODEL_PATH)
print("Model loaded from", MODEL_PATH)


class Features(BaseModel):
    CreditScore: int
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/predict")
def predict_route(features: Features):
    """Effectue une prediction en fonction des caracteristiques fournies.

    Returns: dict avec la prediction (0 ou 1) et le message associe.
    Raises: HTTPException si une erreur survient pendant la prediction.
    """
    try:
        pred = predict(model, features.model_dump())
        message = "Customer will leave" if pred == 1 else "Customer will stay"
        return {"prediction": pred, "result": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prediction : {e}")
