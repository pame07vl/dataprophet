import os
import logging

from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.python import PythonOperator


EXPERIMENT_NAME = "DataProphet-retrain"


def execute_retrain():

    import sys
    import mlflow
    from mlflow.tracking import MlflowClient

    sys.path.insert(0, "/opt/airflow")

    from retrain import main

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    # Comprobar el ultimo run antes del entrenamiento
    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    previous_run_id = None

    if experiment is not None:

        previous_runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=1,
            order_by=["attributes.start_time DESC"]
        )

        if previous_runs:
            previous_run_id = previous_runs[0].info.run_id

    logging.info("Demarrage du reentrainement.")

    # Executer le script retrain.py
    main()

    # Verifier MLflow
    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError(
            "Experience MLflow introuvable."
        )

    new_runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=1,
        order_by=["attributes.start_time DESC"]
    )

    if not new_runs:
        raise RuntimeError(
            "Aucun run trouve dans MLflow."
        )

    new_run = new_runs[0]

    if new_run.info.run_id == previous_run_id:
        raise RuntimeError(
            "Aucun nouveau run MLflow detecte."
        )

    if new_run.info.status != "FINISHED":
        raise RuntimeError(
            "Le nouveau run MLflow n'est pas termine."
        )

    logging.info(
        "Nouveau run MLflow verifie : %s",
        new_run.info.run_id
    )


with DAG(
    dag_id="dag_retrain",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["dataprophet", "retrain"],
) as dag:

    retrain_task = PythonOperator(
        task_id="execute_retrain",
        python_callable=execute_retrain
    )