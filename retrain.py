import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data.pkl"
HELP_DATA_DIR = BASE_DIR / "help_data"

RETRAIN_DATASET_PATH = BASE_DIR / "data" / "retrain_dataset.csv"

TARGET = "anneedeplantation"
MODEL_NAME = "DataProphet"
EXPERIMENT_NAME = "DataProphet-retrain"

NUM_FEATURES = ["latitude", "longitude"]
CAT_FEATURES = [
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
]

MIN_R2_IMPROVEMENT = 0.01


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUM_FEATURES),
        ("cat", categorical_pipeline, CAT_FEATURES),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=1,
        )),
    ])

def load_training_data():

    # Charger le dataset original
    df = pd.read_pickle(DATA_PATH)

    # Charger les corrections preparees par Airflow
    if RETRAIN_DATASET_PATH.exists():

        feedback = pd.read_csv(RETRAIN_DATASET_PATH)

        required_columns = NUM_FEATURES + CAT_FEATURES + [TARGET]

        if all(col in feedback.columns for col in required_columns):

            feedback = feedback[required_columns]

            df = pd.concat(
                [df, feedback],
                ignore_index=True
            )

            print(
                f"Corrections ajoutees : {len(feedback)}"
            )

        else:
            print(
                "Dataset de corrections incompatible."
            )

    else:
        print(
            "Aucun dataset de corrections disponible."
        )

    df = df.dropna(subset=[TARGET])

    return df

def main():
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient(tracking_uri=tracking_uri)

    df = load_training_data()

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    predictions = model.predict(X_valid)

    metrics = {
        "mae": mean_absolute_error(y_valid, predictions),
        "rmse": np.sqrt(mean_squared_error(y_valid, predictions)),
        "r2": r2_score(y_valid, predictions),
    }

    # Récupérer la version actuellement en Production
    production_versions = [
        version
        for version in client.search_model_versions(
            f"name='{MODEL_NAME}'"
        )
        if version.current_stage == "Production"
    ]

    if not production_versions:
        raise RuntimeError("Aucun modèle en Production dans le Registry.")

    production_version = max(
        production_versions,
        key=lambda version: int(version.version)
    )

    production_run = client.get_run(production_version.run_id)
    production_r2 = production_run.data.metrics.get("r2")

    if production_r2 is None:
        raise RuntimeError("La métrique R2 du modèle Production est absente.")

    # Enregistrer le nouvel entraînement
    with mlflow.start_run(run_name="DataProphet_retraining") as run:
        mlflow.log_params({
            "model_type": "RandomForestRegressor",
            "n_estimators": 100,
            "max_depth": 15,
            "random_state": 42,
            "test_size": 0.2,
            "training_rows": len(X_train),
        })

        mlflow.log_metrics(metrics)

        mlflow.log_metric("production_r2", production_r2)

        model_info = mlflow.sklearn.log_model(sk_model=model, name="random_forest_model", skops_trusted_types=["numpy.dtype","sklearn.tree._tree.Tree",],)
        print("\nNouvel entraînement terminé.")
        print(f"R2 Production : {production_r2:.4f}")
        print(f"Nouveau R2    : {metrics['r2']:.4f}")

        if metrics["r2"] > production_r2 + MIN_R2_IMPROVEMENT:
            new_version = client.create_model_version(
                name=MODEL_NAME,
                source=model_info.model_uri,
                run_id=run.info.run_id,
            )

            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=new_version.version,
                stage="Staging",
                archive_existing_versions=False,
            )

            print(f"Nouvelle version {new_version.version} promue en Staging.")

        else:
            print("Aucune promotion : amélioration insuffisante.")       
if __name__ == "__main__":
    main()