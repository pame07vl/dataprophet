from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.trigger_dagrun import (
    TriggerDagRunOperator,
)


with DAG(
    dag_id="dag_mlops_weekly",
    start_date=datetime(2026, 1, 1),
    schedule="0 6 * * 1",
    catchup=False,
    tags=["dataprophet", "mlops", "weekly"],
) as dag:

    preprocessing = TriggerDagRunOperator(
        task_id="trigger_preprocessing",
        trigger_dag_id="dag_preprocessing",
        wait_for_completion=True,
    )

    retrain = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="dag_retrain",
        wait_for_completion=True,
    )

    deploy = TriggerDagRunOperator(
        task_id="trigger_deploy",
        trigger_dag_id="dag_deploy",
        wait_for_completion=True,
    )

    preprocessing >> retrain >> deploy