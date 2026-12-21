from pathlib import Path
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Configuration
DATA_PATH = Path(__file__).parent / "data.pkl"
TARGET = "anneedeplantation"

NUM_FEATURES = ["latitude", "longitude"]
CAT_FEATURES = [
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
]

# Connect to the MLflow tracking server
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
)
mlflow.set_experiment("DataProphet")


def build_pipeline(max_depth):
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
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def main():
    # Load and prepare the dataset
    df = pd.read_pickle(DATA_PATH)
    df = df.dropna(subset=[TARGET])

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Compare two hyperparameter configurations
    for max_depth in [10, 15]:
        with mlflow.start_run(run_name=f"RandomForest_depth_{max_depth}"):
            model = build_pipeline(max_depth)
            model.fit(X_train, y_train)

            predictions = model.predict(X_valid)

            metrics = {
                "mae": mean_absolute_error(y_valid, predictions),
                "rmse": np.sqrt(mean_squared_error(y_valid, predictions)),
                "r2": r2_score(y_valid, predictions),
            }

            mlflow.log_params({
                "model_type": "RandomForestRegressor",
                "n_estimators": 100,
                "max_depth": max_depth,
                "random_state": 42,
                "test_size": 0.2,
            })

            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                sk_model=model,
                name="random_forest_model",
                registered_model_name="DataProphet",
                serialization_format="cloudpickle",
            )

            print(f"\nExperiment: max_depth={max_depth}")
            print(f"MAE:  {metrics['mae']:.3f}")
            print(f"RMSE: {metrics['rmse']:.3f}")
            print(f"R²:   {metrics['r2']:.3f}")


if __name__ == "__main__":
    main()