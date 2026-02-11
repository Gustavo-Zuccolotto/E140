from airflow import DAG
from airflow.sensors.python import PythonSensor
from airflow.providers.http.operators.http import SimpleHttpOperator
from airflow.providers.google.cloud.hooks.bigquery import BigQueryHook
from datetime import datetime

# =========================================================
# GLOBAL CONFIGURATION
# =========================================================
PROJECT_ID = "nidec-ga"
DATASET_ID = "bq_trusted"
TABLE_ID = "PBI_PFX_AI_PREDICTIONS"
CLOUD_RUN_CONN_ID = "nidec_cloud_run_conn"

# Default DAG arguments
default_args = {
    'owner': 'amanda.ds',
    'retries': 0,
    'email_on_failure': False,
}

# =========================================================
# SENSOR FUNCTION
# =========================================================
def check_bq_pendencies():
    """
    BigQuery sensor logic.
    
    Returns:
        True  -> Pending records found (CATEGORY is NULL or empty)
        False -> No pending records (keeps waiting)
    """
    hook = BigQueryHook(gcp_conn_id='google_cloud_default')

    # Optimized query: checks existence only
    sql = f"""
        SELECT 1
        FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
        WHERE CATEGORY IS NULL OR CATEGORY = ''
        LIMIT 1
    """

    records = hook.get_records(sql)

    if records and len(records) > 0:
        print("[SENSOR] Pending records found. Proceeding with processing.")
        return True
    else:
        print("[SENSOR] No pending records found. Waiting...")
        return False

# =========================================================
# DAG DEFINITION
# =========================================================
with DAG(
    dag_id='nidec_ia_processar_novos_materiais',
    default_args=default_args,
    description='Manual trigger to process new materials from the official table (DEFAULT mode)',
    schedule_interval=None,  # Manual execution only
    start_date=datetime(2023, 1, 1),
    catchup=False,
    tags=['nidec', 'ai', 'official'],
) as dag:

    # -----------------------------------------------------
    # TASK 1 - BIGQUERY SENSOR
    # -----------------------------------------------------
    check_new_data = PythonSensor(
        task_id='sensor_check_pending_records',
        python_callable=check_bq_pendencies,
        mode='reschedule',       # Frees worker slot between pokes
        poke_interval=60,        # Check every 60 seconds
        timeout=600              # Stop after 10 minutes
    )

    # -----------------------------------------------------
    # TASK 2 - CLOUD RUN API TRIGGER
    # -----------------------------------------------------
    trigger_api = SimpleHttpOperator(
        task_id='trigger_ai_cloud_run',
        http_conn_id=CLOUD_RUN_CONN_ID,
        endpoint='/trigger',
        method='POST',
        headers={"Content-Type": "application/json"},
        data='{"mode": "DEFAULT"}',  # Official processing flow
        log_response=True
    )

    # Task dependency
    check_new_data >> trigger_api

# =========================================================
# LOCAL SYNTAX TEST (OPTIONAL)
# =========================================================
if __name__ == "__main__":
    print("----- RUNNING LOCAL DAG SYNTAX TEST -----")
    try:
        dag.test()
    except Exception as e:
        print(
            "\n[INFO] DAG syntax is valid. "
            "Connection-related errors are expected when running locally.\n"
            f"{e}"
        )
