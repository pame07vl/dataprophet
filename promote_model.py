import os
import mlflow
from mlflow.tracking import MlflowClient

# Connexion au serveur MLflow
tracking_uri = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

client = MlflowClient(tracking_uri=tracking_uri)

MODEL_NAME = "DataProphet"

# Récupérer les versions du modèle
versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

versions = sorted(versions, key=lambda v: int(v.version))

# Version 1 en Staging
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=1,
    stage="Staging",
    archive_existing_versions=False
)

# Version 2 en Production
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=2,
    stage="Production",
    archive_existing_versions=False
)

# Afficher les versions et leurs statuts
for version in client.search_model_versions(
    f"name='{MODEL_NAME}'"
):
    print(
        f"Version {version.version} : "
        f"{version.current_stage}"
    )