import logging
from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.python import (
    PythonOperator,
    BranchPythonOperator,
)


EXPERIMENT_NAME = "DataProphet-retrain"
MODEL_NAME = "DataProphet"
METRIC_NAME = "r2"
MIN_R2_IMPROVEMENT = 0.01


def evaluate_metrics():
    """Compare le dernier run avec le modèle en Production."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError("Expérience MLflow introuvable.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=1,
        order_by=["attributes.start_time DESC"],
    )

    if not runs:
        raise RuntimeError("Aucun run de réentraînement trouvé.")

    latest_run = runs[0]
    new_r2 = latest_run.data.metrics.get(METRIC_NAME)

    if new_r2 is None:
        raise RuntimeError("La métrique r2 du nouveau run est absente.")

    production_versions = client.get_latest_versions(
        MODEL_NAME,
        stages=["Production"],
    )

    if not production_versions:
        raise RuntimeError("Aucun modèle en Production dans le Registry.")

    production_version = production_versions[0]
    production_run = client.get_run(production_version.run_id)
    production_r2 = production_run.data.metrics.get(METRIC_NAME)

    if production_r2 is None:
        raise RuntimeError("La métrique r2 du modèle Production est absente.")

    logging.info("R2 du nouveau modèle : %.4f", new_r2)
    logging.info("R2 Production : %.4f", production_r2)

    if new_r2 > production_r2 + MIN_R2_IMPROVEMENT:
        logging.info("Le nouveau modèle est meilleur. Promotion autorisée.")
        return "promote_to_production"

    logging.info("Amélioration insuffisante. Promotion ignorée.")
    return "skip_promotion"


def promote_to_production():
    """Promote la dernière version Staging en Production."""
    from mlflow.tracking import MlflowClient
    client = MlflowClient()

    staging_versions = client.get_latest_versions(
        MODEL_NAME,
        stages=["Staging"],
    )

    if not staging_versions:
        raise RuntimeError("Aucune version Staging disponible.")

    staging_version = staging_versions[0]
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    runs = client.search_runs(experiment_ids=[experiment.experiment_id],
    max_results=1,
    order_by=["attributes.start_time DESC"],
    )

    if staging_version.run_id != runs[0].info.run_id:
        raise RuntimeError("La version Staging no corresponde al ultimo entrenamiento.")

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=staging_version.version,
        stage="Production",
        archive_existing_versions=True,
    )

    logging.info(
        "Version %s promue en Production.",
        staging_version.version,
    )


def skip_promotion():
    logging.info(
        "Le modèle actuel reste en Production. Aucune promotion effectuée."
    )


with DAG(
    dag_id="dag_deploy",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["dataprophet", "deploy", "mlflow"],
) as dag:

    evaluate = BranchPythonOperator(
        task_id="evaluate_metrics",
        python_callable=evaluate_metrics,
    )

    promote = PythonOperator(
        task_id="promote_to_production",
        python_callable=promote_to_production,
    )

    skip = PythonOperator(
        task_id="skip_promotion",
        python_callable=skip_promotion,
    )

    evaluate >> [promote, skip]