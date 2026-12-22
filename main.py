import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from schemas import (
    CustomerFeatures,
    PredictionResponse,
    HelpDataRequest
)
from prometheus_client import Counter

import json
import uuid

from datetime import datetime, timezone
from pathlib import Path

ml = {}

PREDICTIONS_PAR_PERIODE = Counter(
    "dataprophet_predictions_total",
    "Nombre de predictions par periode de plantation",
    ["periode"]
)

PERIODES = (
    "Avant 1980",
    "1980-1999",
    "2000-2019",
    "2020 et apres"
)

for periode in PERIODES:
    PREDICTIONS_PAR_PERIODE.labels(periode=periode)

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

# Monitoring Prometheus
Instrumentator().instrument(app).expose(app)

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
	if prediction < 1980:
    		periode = "Avant 1980"
	elif prediction < 2000:
    		periode = "1980-1999"
	elif prediction < 2020:
    		periode = "2000-2019"
	else:
    		periode = "2020 et apres"

	PREDICTIONS_PAR_PERIODE.labels(periode=periode).inc()
	
	return {"prediction": prediction, "label": f"Année de plantation estimée : {round(prediction)}",}

@app.post("/api/helpdata", status_code=201)
def save_helpdata(data: HelpDataRequest):

    # Crear la carpeta help_data si no existe
    help_dir = Path("/app/help_data")
    help_dir.mkdir(parents=True, exist_ok=True)

    # Generar un identificador unico
    feedback_id = str(uuid.uuid4())

    # Fecha de recepcion
    date_reception = datetime.now(timezone.utc).isoformat()

    # Preparar los datos
    feedback = {
        "id": feedback_id,
        "date_reception": date_reception,
        "features": data.features.model_dump(),
        "label_correct": data.label_correct
    }

    # Crear el archivo JSON
    file_path = help_dir / f"{feedback_id}.json"

    # Guardar la correccion
    with file_path.open("x", encoding="utf-8") as f:
        json.dump(feedback, f, indent=4, ensure_ascii=False)

    # Confirmar el registro
    return {
        "status": "success",
        "message": "Correction enregistree avec succes",
        "feedback_id": feedback_id
    }
