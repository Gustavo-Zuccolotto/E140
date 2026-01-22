import pandas as pd
import json
import os
from src import config, data_loader

def save_artifact(data, filename):
    """
    Helper function to save dictionaries as JSON artifacts.
    """
    output_path = os.path.join(config.BASE_DIR, filename)
    os.makedirs(config.BASE_DIR, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    
    print(f"Artifact saved: {filename}")

def clean_dataset(df):
    """
    Removes rows where the GROUP is generic or invalid (e.g., starts with 'OTHER', 'NOT').
    """
    print("Cleaning dataset before extraction...")
    
    if 'GROUP' not in df.columns:
        print(" Warning: 'GROUP' column not found. Skipping cleaning.")
        return df

    initial_rows = len(df)
    mask = ~df['GROUP'].astype(str).str.upper().str.startswith(('OTHER', 'NOT'))
    
    df_clean = df[mask].copy()
    
    removed_rows = initial_rows - len(df_clean)
    print(f"   -> Removed {removed_rows} rows (Generic/Invalid Groups). Remaining: {len(df_clean)}")
    
    return df_clean

def extract_knowledge_maps(df):
    """
    Extracts deterministic rules (Strict One-to-One relationships).
    
    Generates:
    1. strict_vendor_map.json: Vendors that ONLY sell one specific Category.
    2. strict_uom_map.json: UOMs that ONLY belong to one specific Category.
    """
    print("Extracting Strict Knowledge Maps (One-to-One Rules)...")

    # STRICT VENDOR MAP 
    df_vendor = df.dropna(subset=['VENDOR', 'CATEGORY']).copy()
    df_vendor['VENDOR'] = df_vendor['VENDOR'].astype(str).str.strip().str.upper()
    df_vendor['CATEGORY'] = df_vendor['CATEGORY'].astype(str).str.strip().str.upper()
    
    vendor_groups = df_vendor.groupby('VENDOR')['CATEGORY'].unique()
    
    strict_vendor_dict = {
        vendor: categories[0] 
        for vendor, categories in vendor_groups.items() 
        if len(categories) == 1
    }
    
    save_artifact(strict_vendor_dict, "model_artifacts/strict_vendor_map.json")
    print(f"   -> Found {len(strict_vendor_dict)} vendors with a unique category.")


    # STRICT UOM MAP 
    uom_col = 'UOM' 
    
    if uom_col in df.columns:
        df_uom = df.dropna(subset=['CATEGORY', uom_col]).copy()
        df_uom['CATEGORY'] = df_uom['CATEGORY'].astype(str).str.strip().str.upper()
        df_uom[uom_col] = df_uom[uom_col].astype(str).str.strip().str.upper()
        
        uom_groups = df_uom.groupby(uom_col)['CATEGORY'].unique()
        
        strict_uom_dict = {
            uom: categories[0]
            for uom, categories in uom_groups.items()
            if len(categories) == 1
        }

        save_artifact(strict_uom_dict, "model_artifacts/strict_uom_map.json")
        print(f"   -> Found {len(strict_uom_dict)} UOMs that imply a unique category.")
        
    else:
        print(f"Warning: Column '{uom_col}' not found. UOM map skipped.")

def run_training():
    """
    Main training execution flow.
    """
    print("Starting training pipeline...")
    
    # Load Data
    df_input, df_train = data_loader.load_data()
    
    # Clean Data (Remove OTHER/NOT)
    df_clean = clean_dataset(df_train)
    
    # Generate validation artifacts
    extract_knowledge_maps(df_clean)

if __name__ == "__main__":
    run_training()
