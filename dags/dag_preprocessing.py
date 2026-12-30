import csv
import json
import logging

from pathlib import Path
from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.python import PythonOperator


HELP_DATA_DIR = Path("/opt/airflow/help_data")
DATA_DIR = Path("/opt/airflow/data")

OUTPUT_FILE = DATA_DIR / "retrain_dataset.csv"

NUM_FEATURES = [
    "latitude",
    "longitude",
]

CAT_FEATURES = [
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
]

TARGET = "anneedeplantation"

ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def load_and_validate():
    """
    Charger et valider les corrections JSON.
    """

    valid_rows = []

    if not HELP_DATA_DIR.exists():
        logging.info("Le dossier help_data est absent.")
        return valid_rows

    files = sorted(HELP_DATA_DIR.glob("*.json"))

    if not files:
        logging.info("Aucun fichier JSON disponible.")
        return valid_rows

    for file in files:

        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Format attendu :
            # {"features": {...}, "label_correct": 2000}

            if not isinstance(data, dict):
                raise ValueError("Le JSON doit etre un objet")

            features = data.get("features")
            label = data.get("label_correct")

            if not isinstance(features, dict):
                raise ValueError("Features invalides")

            if set(features) != set(ALL_FEATURES):
                raise ValueError("Colonnes incompatibles")

            if type(label) is not int:
                raise ValueError("Label incorrect")

            row = {}

            for col in CAT_FEATURES:
                value = features[col]

                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError(f"Type incorrect : {col}")

                    value = value.strip()

                    if not value:
                        raise ValueError(f"Texte vide : {col}")

                row[col] = value

            for col in NUM_FEATURES:
                value = features[col]

                if value is not None:
                    if isinstance(value, bool):
                        raise ValueError(f"Valeur incorrecte : {col}")

                    value = float(value)

                    if col == "latitude" and not -90 <= value <= 90:
                        raise ValueError("Latitude invalide")

                    if col == "longitude" and not -180 <= value <= 180:
                        raise ValueError("Longitude invalide")

                row[col] = value

            row[TARGET] = label

            valid_rows.append(row)

            logging.info("Fichier valide : %s", file.name)

        except (ValueError, TypeError, OSError, json.JSONDecodeError) as e:
            logging.warning(
                "Fichier ignore : %s | %s",
                file.name,
                e
            )

    logging.info(
        "Nombre de corrections valides : %s",
        len(valid_rows)
    )

    return valid_rows


def prepare_dataset(**context):
    """
    Normaliser et sauvegarder le dataset.
    """

    ti = context["ti"]

    rows = ti.xcom_pull(
        task_ids="load_and_validate"
    )

    if not rows:
        logging.info(
            "Aucune correction valide. Dataset non modifie."
        )
        return

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    columns = ALL_FEATURES + [TARGET]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    logging.info(
        "Dataset cree : %s",
        OUTPUT_FILE
    )

    logging.info(
        "Nombre de lignes : %s",
        len(rows)
    )


with DAG(
    dag_id="dag_preprocessing",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["dataprophet", "preprocessing"],
) as dag:

    task_load = PythonOperator(
        task_id="load_and_validate",
        python_callable=load_and_validate
    )

    task_prepare = PythonOperator(
        task_id="prepare_dataset",
        python_callable=prepare_dataset
    )

    task_load >> task_prepare