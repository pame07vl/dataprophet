import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI

from schemas import CustomerFeatures, PredictionResponse

ml = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
	tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

	mlflow.set_tracking_uri(tracking_uri)
	print(f"Connexion au serveur MLflow : {tracking_uri}")

	model_uri = "models:/DataProphet/Production"
	print(f"Chargement du modèle : {model_uri}")

	ml["model"] = mlflow.sklearn.load_model(model_uri)
	
	print("Modèle chargé avec succès depuis MLflow Registry.")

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
