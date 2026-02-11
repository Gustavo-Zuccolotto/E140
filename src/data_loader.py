import sys
import os
import pandas as pd
from src import config

try:
    from google.cloud import bigquery
except ImportError:
    bigquery = None

# ==========================================
# 1. Column Definitions
# ==========================================

# Columns required for internal processing (AI Logic needs VENDOR, SITE, etc.)
PROCESSING_COLUMNS = [
    "ERP", "MATERIAL", "MATERIAL_DESCRIPTION", 
    "UOM", "CATEGORY_LOCAL", "FAMILY_LOCAL", 
    "VENDOR_NAME", "DRI_CODE", "VENDOR", "VENDOR_LOCAL_NAME", "SITE_NAME", 
    # AI Outputs
    "CATEGORY", "FAMILY", "GROUP", "PBI_KEY", 
    "CONFIDENCE", "REVIEW_STATUS", "STRATEGY",
    "PRED_CAT_2", "PRED_FAM_2", "PRED_GRP_2", "SCORE_2",
    "PRED_CAT_3", "PRED_FAM_3", "PRED_GRP_3", "SCORE_3"
]

# Columns to be saved in the final output (Clean Report)
OUTPUT_COLUMNS = [
    "ERP", "MATERIAL", "MATERIAL_DESCRIPTION", 
    "UOM", "CATEGORY_LOCAL", "FAMILY_LOCAL", "DRI_CODE", 
    # AI Main Outputs
    "CATEGORY", "FAMILY", "GROUP", "PBI_KEY", 
    "CONFIDENCE", "REVIEW_STATUS", "STRATEGY",
    # Suggestions Top 2
    "PRED_CAT_2", "PRED_FAM_2", "PRED_GRP_2", "SCORE_2",
    # Suggestions Top 3
    "PRED_CAT_3", "PRED_FAM_3", "PRED_GRP_3", "SCORE_3"
]

def smart_read_mock(file_path):
    """
    Reads Mock Data (Excel/CSV) handling Metadata headers automatically.
    """
    if not os.path.exists(file_path):
        print(f"[ERROR] File not found: {file_path}")
        return pd.DataFrame()

    ext = os.path.splitext(file_path)[1].lower()
    df = pd.DataFrame()

    try:
        if ext == '.csv':
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline()
            skip = 1 if ("Table name" in first_line or "Last updated" in first_line) else 0
            df = pd.read_csv(file_path, skiprows=skip, dtype=str)
            
        elif ext in ['.xlsx', '.xls']:
            header_idx = 0
            df_preview = pd.read_excel(file_path, header=None, nrows=15, dtype=str)
            for idx, row in df_preview.iterrows():
                if row.astype(str).str.upper().str.contains("MATERIAL").any():
                    header_idx = idx
                    break
            df = pd.read_excel(file_path, header=header_idx, dtype=str)

    except Exception as e:
        print(f"[ERROR] Failed to read {file_path}: {e}")
        return pd.DataFrame()

    return df

def normalize_id(val):
    if pd.isna(val): return "UNKNOWN"
    s = str(val).replace('.0', '').strip().upper()
    return str(int(s)) if s.isdigit() else s

def load_data():
    df_merged = pd.DataFrame()

    # ==========================================
    # 2. Data Loading (Mock or BigQuery)
    # ==========================================
    if config.USE_MOCK_DATA:
        print("[INFO] Loading Mock Data...")
        path_md = f"{config.DATA_RAW}/mock_materials.xlsx"
        path_pfx = f"{config.DATA_RAW}/mock_metadata.xlsx"

        df_md = smart_read_mock(path_md)   
        df_pfx = smart_read_mock(path_pfx) 

        # Standardization
        for df in [df_md, df_pfx]:
            if df.empty: continue
            df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_")
            if "ERP" in df.columns: df["ERP"] = df["ERP"].astype(str).str.strip().str.upper()
            if "MATERIAL" in df.columns: df["MATERIAL"] = df["MATERIAL"].apply(normalize_id)

        # Filter out SAP from input
        if "ERP" in df_md.columns:
             df_md = df_md[~df_md["ERP"].astype(str).str.startswith("SAP")]

        # Prepare Loose Match history
        cols_needed = ["MATERIAL", "CATEGORY", "FAMILY", "GROUP", "MATERIAL_DESCRIPTION", "PBI_KEY"]
        available_cols = [c for c in cols_needed if c in df_pfx.columns]
        
        df_loose = df_pfx.drop_duplicates("MATERIAL")[available_cols].copy()
        
        rename_map = {
            "CATEGORY": "CATEGORY_HISTORY", 
            "FAMILY": "FAMILY_HISTORY", 
            "GROUP": "GROUP_HISTORY", 
            "MATERIAL_DESCRIPTION": "DESC_HISTORY",
            "PBI_KEY": "PBI_KEY_HISTORY"
        }
        df_loose.rename(columns=rename_map, inplace=True)

        # Prepare Strict Match
        subset_cols = ["MATERIAL", "ERP"] + [c for c in df_pfx.columns if c not in ["MATERIAL", "ERP"]]
        df_strict = df_pfx[subset_cols].drop_duplicates(["MATERIAL", "ERP"])
        
        print("[INFO] Performing Merge...")
        # 1. Enrich strict data
        df_merged = pd.merge(df_md, df_strict, on=["MATERIAL", "ERP"], how="left", suffixes=("", "_STRICT"))
        
        feature_cols = ["UOM", "VENDOR_NAME", "VENDOR", "SITE_NAME"]
        for col in feature_cols:
            strict_col = f"{col}_STRICT"
            if col in df_merged.columns and strict_col in df_merged.columns:
                df_merged[col] = df_merged[col].combine_first(df_merged[strict_col])

        # 2. Attach history (Loose match)
        df_merged = pd.merge(df_merged, df_loose, on="MATERIAL", how="left")

    else:
        # --- BIGQUERY LOGIC ---
        print(f"[INFO] Connecting to BigQuery...")
        if not bigquery: sys.exit(1)
        client = bigquery.Client(project=config.GCP_PROJECT_ID)
        
        query = """
        WITH 
        PFX_STRICT AS (
            SELECT * FROM `nidec-ga.bq_trusted.PBI_PFX`
            QUALIFY ROW_NUMBER() OVER(PARTITION BY MATERIAL, ERP ORDER BY PERIOD DESC) = 1
        ),
        PFX_LOOSE AS (
            SELECT * FROM `nidec-ga.bq_trusted.PBI_PFX`
            QUALIFY ROW_NUMBER() OVER(PARTITION BY MATERIAL ORDER BY PERIOD DESC) = 1
        )
        SELECT 
            MD.ERP, MD.MATERIAL, MD.MATERIAL_DESCRIPTION,
            MD.CATEGORY, MD.FAMILY, MD.`GROUP`,
            
            LOOSE.CATEGORY AS CATEGORY_HISTORY,
            LOOSE.FAMILY AS FAMILY_HISTORY,
            LOOSE.`GROUP` AS GROUP_HISTORY,
            LOOSE.MATERIAL_DESCRIPTION AS DESC_HISTORY,
            LOOSE.`PBI KEY` AS PBI_KEY_HISTORY,

            COALESCE(STRICT.`UOM`, MD.UOM) AS UOM,
            COALESCE(STRICT.VENDOR_NAME, MD.VENDOR_NAME) AS VENDOR_NAME,
            STRICT.`VENDOR`,
            STRICT.SITE_NAME,
            STRICT.CATEGORY_LOCAL,
            STRICT.FAMILY_LOCAL,
            STRICT.DRI_CODE, 
            COALESCE(STRICT.`PBI KEY`, MD.`PBI KEY`) AS PBI_KEY

        FROM `nidec-ga.bq_staging.PBI_PFX_MATERIAL_MD` AS MD
        LEFT JOIN PFX_STRICT AS STRICT ON MD.MATERIAL = STRICT.MATERIAL AND MD.ERP = STRICT.ERP
        LEFT JOIN PFX_LOOSE AS LOOSE ON MD.MATERIAL = LOOSE.MATERIAL
        WHERE 
            MD.CATEGORY IS NULL 
            AND (MD.ERP IS NULL OR NOT STARTS_WITH(MD.ERP, 'SAP'))
        """
        try:
            df_merged = client.query(query).to_dataframe()
            df_merged.columns = df_merged.columns.str.strip().str.upper()
        except Exception as e:
            print(f"[ERROR] BigQuery failed: {e}"); sys.exit(1)

    # ==========================================
    # 3. SEGREGATION LOGIC (History vs AI)
    # ==========================================
    
    print("[INFO] Segregating Data (Solved vs. Model Input)...")
    
    desc_new = df_merged['MATERIAL_DESCRIPTION'].astype(str).str.strip().str.upper()
    desc_old = df_merged['DESC_HISTORY'].astype(str).str.strip().str.upper()
    
    # Check for exact history match
    match_exists = (df_merged['CATEGORY_HISTORY'].notna()) & (desc_new == desc_old)
    
    # Validate history labels
    invalid_prefixes = ('OTHER', 'NOT ', 'UNK', 'N/A', 'nan', 'NAN')
    group_hist = df_merged['GROUP_HISTORY'].astype(str).str.strip().str.upper()
    
    is_valid_label = ~group_hist.str.startswith(invalid_prefixes)
    is_valid_label = is_valid_label & (df_merged['GROUP_HISTORY'].notna())
    
    is_solved = match_exists & is_valid_label
    
    # --- DF 1: SOLVED (Direct Output) ---
    df_history = df_merged[is_solved].copy()
    
    if not df_history.empty:
        df_history['CATEGORY'] = df_history['CATEGORY_HISTORY']
        df_history['FAMILY'] = df_history['FAMILY_HISTORY']
        df_history['GROUP'] = df_history['GROUP_HISTORY']
        
        if 'PBI_KEY_HISTORY' in df_history.columns:
             df_history['PBI_KEY'] = df_history['PBI_KEY_HISTORY'].combine_first(df_history['PBI_KEY'])

    cols_to_drop = [c for c in df_history.columns if "_HISTORY" in c]
    df_history = df_history.drop(columns=cols_to_drop, errors='ignore')
    
    # Ensure history DF has all columns needed for saving (Output Columns)
    for col in PROCESSING_COLUMNS:
        if col not in df_history.columns: df_history[col] = None
    df_history = df_history[PROCESSING_COLUMNS]

    # --- DF 2: MODEL INPUT (Send to AI) ---
    df_model = df_merged[~is_solved].copy()
    
    # Critical: Clean all target columns including new AI outputs
    cols_to_clean = [
        "CATEGORY", "FAMILY", "GROUP", "PBI_KEY", 
        "CONFIDENCE", "REVIEW_STATUS", "STRATEGY",
        "PRED_CAT_2", "PRED_FAM_2", "PRED_GRP_2", "SCORE_2",
        "PRED_CAT_3", "PRED_FAM_3", "PRED_GRP_3", "SCORE_3"
    ]
    for col in cols_to_clean:
        df_model[col] = None

    df_model = df_model.drop(columns=cols_to_drop, errors='ignore')
    
    # Ensure model input has all columns needed for processing
    for col in PROCESSING_COLUMNS:
        if col not in df_model.columns: df_model[col] = None
    df_model = df_model[PROCESSING_COLUMNS]
    
    # Debug files (Saving matched history for review)
    os.makedirs(config.DATA_PROCESSED, exist_ok=True)
    
    # Save history using the clean output format
    save_predictions_to_excel(df_history, "history_matched.xlsx")
    df_model.to_excel(os.path.join(config.DATA_PROCESSED, "model_input.xlsx"), index=False)
    
    print(f"\n[LOAD REPORT]")
    print(f" -> Total Loaded:     {len(df_merged)}")
    print(f" -> History Matched:  {len(df_history)} (Skipping AI)")
    print(f" -> Model Input:      {len(df_model)} (Sending to AI)")
    
    return df_model, df_history

def save_predictions_to_excel(df, filename):
    """Helper to save Excel locally with output filter."""
    if df.empty: return
    cols = [c for c in OUTPUT_COLUMNS if c in df.columns]
    path = os.path.join(config.DATA_PROCESSED, filename)
    df[cols].to_excel(path, index=False)

def save_predictions(df_results):
    """
    Saves final results (Mock or BigQuery) applying the OUTPUT filter.
    """
    if df_results.empty: return

    # Filter columns for final report
    cols_to_save = [c for c in OUTPUT_COLUMNS if c in df_results.columns]
    df_clean = df_results[cols_to_save].copy()

    if config.USE_MOCK_DATA:
        output_path = os.path.join(config.DATA_PROCESSED, "ai_output_predictions.xlsx")
        df_clean.to_excel(output_path, index=False)
        print(f"[MOCK] Results saved to: {output_path}")
    else:
        if not bigquery: return
        client = bigquery.Client(project=config.GCP_PROJECT_ID)
        
        bq_table = f"{config.GCP_PROJECT_ID}.bq_trusted.PBI_PFX_AI_PREDICTIONS"
        job_config = bigquery.LoadJobConfig(
            write_disposition="WRITE_APPEND", 
            schema_update_options=["ALLOW_FIELD_ADDITION"]
        )
        try:
            job = client.load_table_from_dataframe(df_clean, bq_table, job_config=job_config)
            job.result()
            print(f"[SUCCESS] Uploaded {len(df_clean)} rows to BigQuery.")
        except Exception as e:
            print(f"[ERROR] BigQuery upload failed: {e}")