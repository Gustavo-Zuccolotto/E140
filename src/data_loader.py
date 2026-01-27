import sys
import os
import pandas as pd
from src import config

try:
    from google.cloud import bigquery
except ImportError:
    bigquery = None

FINAL_COLUMNS = [
    "ERP", "MATERIAL", "MATERIAL_DESCRIPTION", 
    "UOM", "VENDOR_NAME", "VENDOR_LOCAL_NAME", "VENDOR", "SITE_NAME", "SPEND_PO_TC", "DRI_CODE", "PBI_KEY",
    "CATEGORY", "FAMILY", "GROUP", 
    "CATEGORY_HISTORY", "FAMILY_HISTORY", "GROUP_HISTORY", "DESC_HISTORY"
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
            # Check for metadata in first line
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline()
            
            skip = 1 if ("Table name" in first_line or "Last updated" in first_line) else 0
            df = pd.read_csv(file_path, skiprows=skip, dtype=str)
            
        elif ext in ['.xlsx', '.xls']:
            # Find header row dynamically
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

    if config.USE_MOCK_DATA:
        print("[INFO] Loading Mock Data...")
        # Paths aligned with your structure
        path_md = f"{config.DATA_RAW}/mock_materials.xlsx"
        path_pfx = f"{config.DATA_RAW}/mock_metadata.csv"

        df_md = smart_read_mock(path_md)
        df_pfx = smart_read_mock(path_pfx)

        # Standardization
        for df in [df_md, df_pfx]:
            if df.empty: continue
            df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_")
            if "ERP" in df.columns: df["ERP"] = df["ERP"].astype(str).str.strip().str.upper()
            if "MATERIAL" in df.columns: df["MATERIAL"] = df["MATERIAL"].apply(normalize_id)

        # --- IMPORTANT: Filter Logic from your original code ---
        # "MD.ERP IS NULL OR NOT STARTS_WITH(MD.ERP, 'SAP')"
        #if "ERP" in df_md.columns:
             # Keep only NON-SAP rows for prediction (as per BQ Logic)
             #df_md = df_md[~df_md["ERP"].astype(str).str.startswith("SAP")]

        # Prepare History (Loose Match)
        cols_needed = ["MATERIAL", "CATEGORY", "FAMILY", "GROUP", "MATERIAL_DESCRIPTION"]
        available_cols = [c for c in cols_needed if c in df_pfx.columns]
        
        df_loose = df_pfx.drop_duplicates("MATERIAL")[available_cols].copy()
        
        # Rename for History Tracking
        rename_map = {
            "CATEGORY": "CATEGORY_HISTORY", "FAMILY": "FAMILY_HISTORY", 
            "GROUP": "GROUP_HISTORY", "MATERIAL_DESCRIPTION": "DESC_HISTORY"
        }
        df_loose.rename(columns=rename_map, inplace=True)

        # Prepare Strict Match (Metadata Enrichment)
        subset_cols = ["MATERIAL", "ERP"] + [c for c in df_pfx.columns if c not in ["MATERIAL", "ERP"]]
        df_strict = df_pfx[subset_cols].drop_duplicates(["MATERIAL", "ERP"])
        
        print("[INFO] Performing Strict Merge (Features)...")
        df_merged = pd.merge(df_md, df_strict, on=["MATERIAL", "ERP"], how="left", suffixes=("", "_STRICT"))
        
        # Coalesce Columns (Fill missing info from Strict Match)
        feature_cols = ["UOM", "VENDOR_NAME", "VENDOR", "SITE_NAME"]
        for col in feature_cols:
            strict_col = f"{col}_STRICT"
            if col in df_merged.columns and strict_col in df_merged.columns:
                df_merged[col] = df_merged[col].combine_first(df_merged[strict_col])

        df_merged = pd.merge(df_merged, df_loose, on="MATERIAL", how="left")

    else:
        # --- BIGQUERY LOGIC (UNCHANGED) ---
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
            COALESCE(STRICT.`UOM`, MD.UOM) AS UOM,
            COALESCE(STRICT.VENDOR_NAME, MD.VENDOR_NAME) AS VENDOR_NAME,
            STRICT.`VENDOR`,
            STRICT.SITE_NAME,
            STRICT.SPEND_PO_TC, STRICT.DRI_CODE, STRICT.`PBI KEY` AS PBI_KEY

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

    # Ensure all final columns exist
    for col in FINAL_COLUMNS:
        if col not in df_merged.columns: df_merged[col] = None
    df_final = df_merged[FINAL_COLUMNS]

    print("[INFO] Segregating Data (Solved vs. Model Input)...")
    
    # Logic to separate what is ALREADY solved by history vs what needs AI
    desc_new = df_final['MATERIAL_DESCRIPTION'].astype(str).str.strip().str.upper()
    desc_old = df_final['DESC_HISTORY'].astype(str).str.strip().str.upper()
    
    # Solved if: History exists AND Description is identical
    match_exists = (df_final['CATEGORY_HISTORY'].notna()) & (desc_new == desc_old)
    
    # Extra check: History label must not be "OTHER" or "NOT CATEGORIZED"
    invalid_prefixes = ('OTHER', 'NOT ', 'UNK', 'N/A')
    group_hist = df_final['GROUP_HISTORY'].astype(str).str.strip().str.upper()
    is_valid_label = ~group_hist.str.startswith(invalid_prefixes)
    
    is_solved = match_exists & is_valid_label
    
    df_history = df_final[is_solved].copy()
    df_model = df_final[~is_solved].copy()
    
    # Reset columns for model input
    for col in ["CATEGORY", "FAMILY", "GROUP"]:
        df_model[col] = None
    
    os.makedirs(config.DATA_PROCESSED, exist_ok=True)
    df_history.to_excel(os.path.join(config.DATA_PROCESSED, "history_matched.xlsx"), index=False)
    df_model.to_excel(os.path.join(config.DATA_PROCESSED, "model_input.xlsx"), index=False)
    
    print(f"\n[LOAD REPORT]")
    print(f" -> Total Loaded:     {len(df_final)}")
    print(f" -> History Matched:  {len(df_history)}")
    print(f" -> Model Input:      {len(df_model)}")
    
    return df_model, df_history

def save_predictions(df_results):
    """
    Saves the inference results to BigQuery (Production) or Excel (Mock).
    """
    if df_results.empty: return

    if config.USE_MOCK_DATA:
        output_path = os.path.join(config.DATA_PROCESSED, "ai_output_predictions.xlsx")
        df_results.to_excel(output_path, index=False)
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
            job = client.load_table_from_dataframe(df_results, bq_table, job_config=job_config)
            job.result()
            print(f"[SUCCESS] Uploaded {len(df_results)} rows to BigQuery.")
        except Exception as e:
            print(f"[ERROR] BigQuery upload failed: {e}")