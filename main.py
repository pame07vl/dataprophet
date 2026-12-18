from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI

from schemas import CustomerFeatures, PredictionResponse

MODEL_PATH = Path(__file__).parent / "model.joblib"
ml = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
	ml["model"] = joblib.load(MODEL_PATH)
	yield
	ml.clear()

app= FastAPI(title= "DataProphet API",description="API de prediction utilisant un modele de Machine Learning",
    version="1.0.0", lifespan=lifespan,)

@app.get("/")
def home():
	return {"message": "Bienvenue a DataProphet"}

@app.get("/health")
def health():
	return {"status": "ok"}

@app.post("/api/predict", response_model= PredictionResponse)

def predict(data: CustomerFeatures):
	df = pd.DataFrame([data.model_dump()])
	df = df.where(df.notna(), np.nan)
	prediction = float(ml["model"].predict(df)[0])
	return {"prediction": prediction, "label": f"Année de plantation estimée : {round(prediction)}",}
