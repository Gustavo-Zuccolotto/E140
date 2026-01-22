import sys
import os
import pandas as pd
from src import config

try:
    from google.cloud import bigquery
except ImportError:
    bigquery = None

# Final structure required for the pipeline
FINAL_COLUMNS = [
    "ERP", "MATERIAL", "MATERIAL_DESCRIPTION", 
    "UOM", "VENDOR_NAME", "VENDOR_LOCAL_NAME", "VENDOR", "SITE_NAME", "SPEND_PO_TC", "DRI_CODE", "PBI_KEY",
    "CATEGORY", "FAMILY", "GROUP", 
    "CATEGORY_HISTORY", "FAMILY_HISTORY", "GROUP_HISTORY", "DESC_HISTORY"
]

def find_header_row(file_path):
    """Detects header index by looking for 'MATERIAL' column."""
    try:
        df_preview = pd.read_excel(file_path, header=None, nrows=15, dtype=str)
        for idx, row in df_preview.iterrows():
            if row.astype(str).str.upper().str.contains("MATERIAL").any():
                return idx
        return 0
    except Exception: return 0

def normalize_id(val):
    """Standardizes Material ID (removes decimals/leading zeros)."""
    if pd.isna(val): return "UNKNOWN"
    s = str(val).replace('.0', '').strip().upper()
    return str(int(s)) if s.isdigit() else s

def load_data():
    df_merged = pd.DataFrame()

    if config.USE_MOCK_DATA:
        print("[INFO] Loading Mock Data...")
        path_md = f"{config.DATA_RAW}/mock_materials.xlsx"
        path_pfx = f"{config.DATA_RAW}/mock_metadata.xlsx"

        if not os.path.exists(path_md):
            print(f"[ERROR] File not found: {path_md}"); sys.exit(1)

        # Load raw data
        df_md = pd.read_excel(path_md, header=find_header_row(path_md), dtype=str)
        df_pfx = pd.read_excel(path_pfx, dtype=str)

        # Standardize columns
        for df in [df_md, df_pfx]:
            df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_")
            if "ERP" in df.columns: df["ERP"] = df["ERP"].astype(str).str.strip().str.upper()
            if "MATERIAL" in df.columns: df["MATERIAL"] = df["MATERIAL"].apply(normalize_id)

        # --- LOGIC STEP 1: Filter Input (Ignore SAP inputs) ---
        if "ERP" in df_md.columns:
            df_md = df_md[~df_md["ERP"].str.startswith("SAP")]

        # --- LOGIC STEP 3 PREP: Full History Lookup (Includes SAP for reference) ---
        # Loose Match: Used for Category/Family history
        df_loose = df_pfx.drop_duplicates("MATERIAL")[["MATERIAL", "CATEGORY", "FAMILY", "GROUP", "MATERIAL_DESCRIPTION"]]
        df_loose.rename(columns={
            "CATEGORY": "CATEGORY_HISTORY", "FAMILY": "FAMILY_HISTORY", 
            "GROUP": "GROUP_HISTORY", "MATERIAL_DESCRIPTION": "DESC_HISTORY"
        }, inplace=True)

        # --- LOGIC STEP 1 & 2: Strict Merge (Material + ERP) ---
        # Strict Match: Used for Features (Vendor, UOM, Site)
        df_strict = df_pfx.drop_duplicates(["MATERIAL", "ERP"])
        
        print("[INFO] Performing Strict Merge (Features)...")
        df_merged = pd.merge(df_md, df_strict, on=["MATERIAL", "ERP"], how="left", suffixes=("", "_STRICT"))
        
        # Enrich features from Strict Match
        feature_cols = ["UOM", "VENDOR_NAME", "VENDOR", "SITE_NAME"]
        for col in feature_cols:
            if col in df_merged.columns and f"{col}_STRICT" in df_merged.columns:
                df_merged[col] = df_merged[col].combine_first(df_merged[f"{col}_STRICT"])

        # Attach History (Loose Match)
        df_merged = pd.merge(df_merged, df_loose, on="MATERIAL", how="left")

    else:
        # --- BIGQUERY IMPLEMENTATION ---
        print(f"[INFO] Connecting to BigQuery...")
        if not bigquery: sys.exit(1)
        client = bigquery.Client(project=config.GCP_PROJECT_ID)
        
        query = """
        WITH 
        PFX_STRICT AS (
            -- Step 1/2: Strict Context (Same ERP) -> For Features
            SELECT * FROM `nidec-ga.bq_trusted.PBI_PFX`
            QUALIFY ROW_NUMBER() OVER(PARTITION BY MATERIAL, ERP ORDER BY PERIOD DESC) = 1
        ),
        PFX_LOOSE AS (
            -- Step 3: Global Context (Includes SAP) -> For Classification History
            SELECT * FROM `nidec-ga.bq_trusted.PBI_PFX`
            QUALIFY ROW_NUMBER() OVER(PARTITION BY MATERIAL ORDER BY PERIOD DESC) = 1
        )
        SELECT 
            MD.ERP, MD.MATERIAL, MD.MATERIAL_DESCRIPTION,
            
            -- Targets (Init as MD values or NULL)
            MD.CATEGORY, MD.FAMILY, MD.`GROUP`,
            
            -- History Reference (From Global Context)
            LOOSE.CATEGORY AS CATEGORY_HISTORY,
            LOOSE.FAMILY AS FAMILY_HISTORY,
            LOOSE.`GROUP` AS GROUP_HISTORY,
            LOOSE.MATERIAL_DESCRIPTION AS DESC_HISTORY,

            -- Features (From Strict Context)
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
            -- Step 1: Ignore SAP inputs
            AND (MD.ERP IS NULL OR NOT STARTS_WITH(MD.ERP, 'SAP'))
        """
        try:
            df_merged = client.query(query).to_dataframe()
            df_merged.columns = df_merged.columns.str.strip().str.upper()
        except Exception as e:
            print(f"[ERROR] BigQuery failed: {e}"); sys.exit(1)

    # Ensure final schema
    for col in FINAL_COLUMNS:
        if col not in df_merged.columns: df_merged[col] = None
    df_final = df_merged[FINAL_COLUMNS]

    # --- LOGIC STEP 3: Segregation (The Output Split) ---
    print("[INFO] Segregating Data (Solved vs. Model Input)...")
    
    desc_new = df_final['MATERIAL_DESCRIPTION'].astype(str).str.strip().str.upper()
    desc_old = df_final['DESC_HISTORY'].astype(str).str.strip().str.upper()
    
    # Check: Material exists in History AND Description is identical
    is_history_match = (df_final['CATEGORY_HISTORY'].notna()) & (desc_new == desc_old)
    
    # 1. Solved Items (Go straight to Output)
    df_history = df_final[is_history_match].copy()
    
    # 2. Model Inputs (Need Prediction)
    df_model = df_final[~is_history_match].copy()
    
    # IMPORTANT: Clear targets for the model to ensure pure prediction/imputation
    for col in ["CATEGORY", "FAMILY", "GROUP"]:
        df_model[col] = None
    
    # Save files
    os.makedirs(config.DATA_PROCESSED, exist_ok=True)
    path_history = os.path.join(config.DATA_PROCESSED, "history_matched.xlsx")
    path_model = os.path.join(config.DATA_PROCESSED, "model_input.xlsx")
    
    df_history.to_excel(path_history, index=False)
    df_model.to_excel(path_model, index=False)
    
    print(f"\n[LOAD REPORT]")
    print(f" -> Total Loaded:     {len(df_final)}")
    print(f" -> History Matched:  {len(df_history)} (Exact description match)")
    print(f" -> Model Input:      {len(df_model)} (New items or description mismatch)")
    
    return df_model, df_history