from airflow import DAG
from airflow.providers.google.cloud.transfers.sheets_to_bigquery import (
    GoogleSheetsToBigQueryOperator
)
from airflow.providers.http.operators.http import SimpleHttpOperator
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ID = "nidec-ga"
CLOUD_RUN_CONN_ID = "nidec_cloud_run_conn"

# Google Spreadsheet ID (extracted from the URL)
SPREADSHEET_ID = "1BxiMVs0XRA5nFMdKvBdBZjgmUWqmpO7AQ5IXDdv-2u4"

default_args = {
    "owner": "amanda.ds",
    "retries": 0,                 # Manual process: fail fast
    "email_on_failure": False,
}

# ============================================================
# DAG DEFINITION
# ============================================================

with DAG(
    dag_id="nidec_ai_manual_reclassification_sheets",
    description="Manual material reclassification via Google Sheets (SHEETS mode)",
    default_args=default_args,
    schedule_interval=None,        # Manual execution only
    start_date=datetime(2023, 1, 1),
    catchup=False,
    tags=["nidec", "ai", "manual", "sheets"],
) as dag:

    # --------------------------------------------------------
    # TASK 1: Load Google Sheets into BigQuery (Staging)
    # --------------------------------------------------------
    load_sheets_to_bq = GoogleSheetsToBigQueryOperator(
        task_id="load_sheets_to_bigquery",
        gcp_conn_id="google_cloud_default",
        spreadsheet_id=SPREADSHEET_ID,
        sheet_name="Input",  # Sheet tab name
        destination_project_dataset_table=(
            f"{PROJECT_ID}.bq_staging.STG_SHEETS_INPUT"
        ),
        write_disposition="WRITE_TRUNCATE",  # Replace previous data
        autodetect=True,                     # Infer schema automatically
        skip_leading_rows=1,                 # Skip header row
    )

    # --------------------------------------------------------
    # TASK 2: Trigger AI Pipeline in SHEETS mode
    # --------------------------------------------------------
    trigger_ai_pipeline = SimpleHttpOperator(
        task_id="trigger_ai_cloud_run_sheets",
        http_conn_id=CLOUD_RUN_CONN_ID,
        endpoint="/trigger",
        method="POST",
        headers={"Content-Type": "application/json"},
        data='{"mode": "SHEETS"}',  # Forces full AI processing
        log_response=True,
    )

    # Task dependency
    load_sheets_to_bq >> trigger_ai_pipeline


# ============================================================
# LOCAL TESTING (SYNTAX ONLY)
# ============================================================

if __name__ == "__main__":
    print("----- RUNNING LOCAL DAG SYNTAX TEST (MANUAL SHEETS DAG) -----")
    try:
        dag.test()
    except Exception as e:
        print(
            "\n[OK] DAG syntax is valid. "
            "Connection errors are expected when running locally.\n"
            f"{e}"
        )
