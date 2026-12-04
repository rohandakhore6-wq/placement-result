from contextlib import asynccontextmanager
from typing import List

import keras
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "model.keras"
model = None


class PredictionInput(BaseModel):
    features: List[float] = Field(
        ...,
        min_length=10,
        max_length=10,
        description="List of exactly 10 numerical input features",
        examples=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]],
    )


class BatchPredictionInput(BaseModel):
    instances: List[List[float]] = Field(
        ...,
        min_length=1,
        description="List of rows, each containing 10 numerical features",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = keras.models.load_model(MODEL_PATH)
    yield
    model = None


app = FastAPI(title="Keras Sequential Model API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(payload: PredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    x = np.array([payload.features], dtype=np.float32)
    prob = float(model.predict(x, verbose=0)[0][0])
    predicted_class = int(prob >= 0.5)

    return {
        "probability": prob,
        "prediction": predicted_class,
    }


@app.post("/predict-batch")
def predict_batch(payload: BatchPredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    for idx, row in enumerate(payload.instances):
        if len(row) != 10:
            raise HTTPException(
                status_code=422,
                detail=f"Row {idx} must have exactly 10 features, got {len(row)}.",
            )

    x = np.array(payload.instances, dtype=np.float32)
    probs = model.predict(x, verbose=0).reshape(-1)

    results = [
        {"probability": float(p), "prediction": int(p >= 0.5)}
        for p in probs
    ]
    return {"predictions": results}
