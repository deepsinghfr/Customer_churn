"""FastAPI service for the trained churn model."""
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_prediction.features import prepare_features

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/churn_model.joblib"))
app = FastAPI(title="Customer Churn Prediction API", description="Predict the probability that a telecom customer will churn.", version="1.0.0")
_bundle = None


def load_bundle():
    global _bundle
    if _bundle is None and MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class CustomerRequest(BaseModel):
    customer: dict[str, Any] = Field(..., description="One customer record using Telco dataset feature names.")


class BatchRequest(BaseModel):
    customers: list[dict[str, Any]] = Field(..., min_length=1, description="A non-empty list of customer records.")


def predict_records(records):
    bundle = load_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail=f"Model artifact not found at {MODEL_PATH}. Train the model first.")
    features = prepare_features(pd.DataFrame(records)).reindex(columns=bundle["feature_columns"])
    try:
        model = bundle["model"]
        probabilities = model.predict_proba(features)[:, 1]
        labels = model.predict(features)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not process input: {exc}") from exc
    return [{"prediction": "Yes" if int(label) == 1 else "No", "churn_probability": round(float(prob), 6)}
            for label, prob in zip(labels, probabilities)]


@app.get("/")
def root():
    return {"service": "Customer Churn Prediction API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    available = load_bundle() is not None
    return {"status": "ok" if available else "model_not_loaded", "model_available": available}


@app.post("/predict")
def predict(request: CustomerRequest):
    return predict_records([request.customer])[0]


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    return {"predictions": predict_records(request.customers)}
