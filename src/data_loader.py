import sys
import pandas as pd
from src import config

try:
    from google.cloud import bigquery
except ImportError:
    bigquery = None

# =============================================================================
# COLUMN DEFINITIONS
# =============================================================================

# Columns used internally during processing and enrichment
PROCESSING_COLUMNS = [
    "ERP", "MATERIAL", "MATERIAL_DESCRIPTION",
    "UOM", "CATEGORY_LOCAL", "FAMILY_LOCAL",
    "VENDOR_NAME", "DRI_CODE", "VENDOR", "VENDOR_LOCAL_NAME", "SITE_NAME",
    "CATEGORY", "FAMILY", "GROUP", "PBI_KEY",
    "CONFIDENCE", "REVIEW_STATUS", "STRATEGY",
    "PRED_CAT_2", "PRED_FAM_2", "PRED_GRP_2", "SCORE_2",
    "PRED_CAT_3", "PRED_FAM_3", "PRED_GRP_3", "SCORE_3"
]

# Final schema persisted to BigQuery output tables
OUTPUT_COLUMNS = [
    "ERP", "MATERIAL", "MATERIAL_DESCRIPTION",
    "UOM", "CATEGORY_LOCAL", "FAMILY_LOCAL", "DRI_CODE",
    "VENDOR_NAME", "SITE_NAME",
    "CATEGORY", "FAMILY", "GROUP", "PBI_KEY",
    "CONFIDENCE", "REVIEW_STATUS", "STRATEGY",
    "PRED_CAT_2", "PRED_FAM_2", "PRED_GRP_2", "SCORE_2",
    "PRED_CAT_3", "PRED_FAM_3", "PRED_GRP_3", "SCORE_3"
]

# =============================================================================
# DATA LOADER
# =============================================================================

def load_data(mode: str = "DEFAULT"):
    """
    Loads input data from BigQuery according to the execution mode.

    Modes:
        - SHEETS  : Manual recategorization (forces all records to AI)
        - DEFAULT : Automatic flow using history matching + AI fallback

    Returns:
        df_model   -> Records to be processed by the AI model
        df_history -> Records resolved using historical data
    """

    if config.USE_MOCK_DATA:
        return pd.DataFrame(), pd.DataFrame()

    if not bigquery:
        sys.exit("[ERROR] google-cloud-bigquery library not available.")

    print(f"[INFO] Connecting to BigQuery (Mode: {mode})...")
    client = bigquery.Client(project=config.GCP_PROJECT_ID)

    # =========================================================================
    # SCENARIO A — SHEETS (MANUAL RECATEGORIZATION)
    # =========================================================================
    if mode == "SHEETS":
        print("[LOADER] SHEETS MODE — Forcing 100% AI processing")

        # NOTE:
        # - STG_SHEETS_INPUT remains in bq_staging (loaded by Airflow)
        # - Metadata enrichment is done via bq_refined.PBI_PFX
        query = f"""
        WITH PFX_METADATA AS (
            SELECT *
            FROM `{config.GCP_PROJECT_ID}.bq_refined.PBI_PFX`
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY MATERIAL, ERP
                ORDER BY PERIOD DESC
            ) = 1
        )
        SELECT
            INPUT.ERP,
            INPUT.MATERIAL,
            INPUT.MATERIAL_DESCRIPTION,
            COALESCE(PFX.VENDOR_NAME, INPUT.VENDOR_NAME) AS VENDOR_NAME,
            COALESCE(PFX.SITE_NAME, INPUT.SITE_NAME)     AS SITE_NAME,
            COALESCE(PFX.UOM, INPUT.UOM)                 AS UOM,
            PFX.DRI_CODE,
            PFX.CATEGORY_LOCAL,
            PFX.FAMILY_LOCAL
        FROM `{config.GCP_PROJECT_ID}.bq_staging.STG_SHEETS_INPUT` INPUT
        LEFT JOIN PFX_METADATA PFX
            ON INPUT.MATERIAL = PFX.MATERIAL
           AND INPUT.ERP = PFX.ERP
        """

        try:
            df_model = client.query(query).to_dataframe()
            df_model.columns = df_model.columns.str.strip().str.upper()

            # Initialize AI output columns
            for col in [
                "CATEGORY", "FAMILY", "GROUP", "PBI_KEY",
                "CONFIDENCE", "REVIEW_STATUS", "STRATEGY",
                "PRED_CAT_2", "PRED_FAM_2", "PRED_GRP_2", "SCORE_2",
                "PRED_CAT_3", "PRED_FAM_3", "PRED_GRP_3", "SCORE_3"
            ]:
                df_model[col] = None

            print(f"[LOADER] Loaded {len(df_model)} rows from Google Sheets.")
            return df_model, pd.DataFrame()

        except Exception as exc:
            print(f"[ERROR] Failed to load data from Sheets: {exc}")
            return pd.DataFrame(), pd.DataFrame()

    # =========================================================================
    # SCENARIO B — DEFAULT (AUTOMATIC FLOW)
    # =========================================================================
    print("[LOADER] DEFAULT MODE — History validation + AI fallback")

    # NOTES:
    # - Input source: bq_trusted.PBI_PFX_MATERIAL_MD
    # - History source: bq_refined.PBI_PFX (strict and loose strategies)
    query = f"""
    WITH RAW_INPUT AS (
        SELECT *
        FROM `{config.GCP_PROJECT_ID}.bq_trusted.PBI_PFX_MATERIAL_MD`
        WHERE (CATEGORY IS NULL OR CATEGORY = '')
          AND (ERP IS NULL OR NOT STARTS_WITH(ERP, 'SAP'))
        LIMIT 2000
    ),
    PFX_STRICT AS (
        SELECT *
        FROM `{config.GCP_PROJECT_ID}.bq_refined.PBI_PFX`
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY MATERIAL, ERP
            ORDER BY PERIOD DESC
        ) = 1
    ),
    PFX_LOOSE AS (
        SELECT *
        FROM `{config.GCP_PROJECT_ID}.bq_refined.PBI_PFX`
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY MATERIAL
            ORDER BY PERIOD DESC
        ) = 1
    )
    SELECT
        MD.ERP,
        MD.MATERIAL,
        MD.MATERIAL_DESCRIPTION,

        LOOSE.CATEGORY              AS CATEGORY_HISTORY,
        LOOSE.FAMILY                AS FAMILY_HISTORY,
        LOOSE.`GROUP`               AS GROUP_HISTORY,
        LOOSE.MATERIAL_DESCRIPTION  AS DESC_HISTORY,
        LOOSE.`PBI KEY`             AS PBI_KEY_HISTORY,

        COALESCE(STRICT.UOM, MD.UOM) AS UOM,
        COALESCE(STRICT.VENDOR_NAME, MD.VENDOR_NAME) AS VENDOR_NAME,
        STRICT.SITE_NAME,
        STRICT.DRI_CODE,
        COALESCE(STRICT.`PBI KEY`, MD.`PBI KEY`) AS PBI_KEY

    FROM RAW_INPUT MD
    LEFT JOIN PFX_STRICT STRICT
        ON MD.MATERIAL = STRICT.MATERIAL
       AND MD.ERP = STRICT.ERP
    LEFT JOIN PFX_LOOSE LOOSE
        ON MD.MATERIAL = LOOSE.MATERIAL
    """

    try:
        df = client.query(query).to_dataframe()
        df.columns = df.columns.str.strip().str.upper()
    except Exception as exc:
        print(f"[ERROR] Failed to load default data: {exc}")
        return pd.DataFrame(), pd.DataFrame()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # =========================================================================
    # HISTORY MATCHING LOGIC
    # =========================================================================
    desc_new = df["MATERIAL_DESCRIPTION"].astype(str).str.strip().str.upper()
    desc_old = df["DESC_HISTORY"].astype(str).str.strip().str.upper()

    exact_match = df["CATEGORY_HISTORY"].notna() & (desc_new == desc_old)

    invalid_prefixes = ("OTHER", "NOT ", "UNK", "N/A", "NAN")
    group_hist = df["GROUP_HISTORY"].astype(str).str.strip().str.upper()
    valid_group = (
        ~group_hist.str.startswith(invalid_prefixes)
        & df["GROUP_HISTORY"].notna()
    )

    solved_mask = exact_match & valid_group

    # -------------------------------------------------------------------------
    # Records resolved using historical data
    # -------------------------------------------------------------------------
    df_history = df[solved_mask].copy()
    if not df_history.empty:
        df_history["CATEGORY"] = df_history["CATEGORY_HISTORY"]
        df_history["FAMILY"] = df_history["FAMILY_HISTORY"]
        df_history["GROUP"] = df_history["GROUP_HISTORY"]
        df_history["PBI_KEY"] = df_history["PBI_KEY_HISTORY"]
        df_history["STRATEGY"] = "HISTORY_EXACT_MATCH"

    # -------------------------------------------------------------------------
    # Records sent to AI model
    # -------------------------------------------------------------------------
    df_model = df[~solved_mask].copy()
    for col in ["CATEGORY", "FAMILY", "GROUP", "PBI_KEY", "STRATEGY"]:
        df_model[col] = None

    drop_cols = [c for c in df.columns if c.endswith("_HISTORY")]
    df_history.drop(columns=drop_cols, inplace=True, errors="ignore")
    df_model.drop(columns=drop_cols, inplace=True, errors="ignore")

    print(f"[LOADER] History resolved: {len(df_history)} records")
    print(f"[LOADER] Sent to AI model: {len(df_model)} records")

    return df_model, df_history

# =============================================================================
# SAVE RESULTS
# =============================================================================

def save_predictions(df_results: pd.DataFrame, mode: str = "DEFAULT"):
    """
    Persists processed results to the appropriate BigQuery output table.
    """

    if df_results.empty or not bigquery:
        return

    cols_to_save = [c for c in OUTPUT_COLUMNS if c in df_results.columns]
    df_clean = df_results[cols_to_save].copy()

    df_clean = df_clean.astype(str)
    df_clean = df_clean.replace(["nan", "NaN", "None"], None)

    client = bigquery.Client(project=config.GCP_PROJECT_ID)

    if mode == "SHEETS":
        table_id = f"{config.GCP_PROJECT_ID}.bq_trusted.PBI_SHEETS_OUTPUT"
        print(f"[SAVE] Writing results to SHEETS output table: {table_id}")
    else:
        table_id = f"{config.GCP_PROJECT_ID}.bq_trusted.PBI_MATERIAL_OUTPUT"
        print(f"[SAVE] Writing results to OFFICIAL output table: {table_id}")

    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_APPEND",
        schema_update_options=["ALLOW_FIELD_ADDITION"]
    )

    try:
        job = client.load_table_from_dataframe(
            df_clean,
            table_id,
            job_config=job_config
        )
        job.result()
        print(f"[SUCCESS] Uploaded {len(df_clean)} rows to {table_id}.")
    except Exception as exc:
        print(f"[ERROR] Failed to save results to BigQuery: {exc}")
