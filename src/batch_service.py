import time
import requests
import pandas as pd
import os
import numpy as np
from src.data_loader import load_data, save_predictions

API_URL = f"http://127.0.0.1:{os.getenv('PORT', '8000')}/predict_batch"
BATCH_SIZE = 50 

def sanitize_value(val):
    """
    Converts NaN/None to empty string to comply with JSON format.
    """
    if pd.isna(val) or val is None:
        return ""
    return str(val).strip()

def process_batch():
    print(f"[INFO] Starting Batch Processing: {pd.Timestamp.now()}...")
    try:
        df_input, _ = load_data()
        if df_input.empty: 
            print("[INFO] No data to process.")
            return

        print(f"[INFO] Processing {len(df_input)} items in chunks of {BATCH_SIZE}...")
        all_results = []

        for i in range(0, len(df_input), BATCH_SIZE):
            chunk = df_input.iloc[i : i + BATCH_SIZE]
            
            # Prepare Payload with Sanitization (Fixes JSON 'nan' error)
            payload = []
            for _, row in chunk.iterrows():
                payload.append({
                    "site": sanitize_value(row.get("SITE_NAME")),
                    "vendor": sanitize_value(row.get("VENDOR_NAME")),
                    "description": sanitize_value(row.get("MATERIAL_DESCRIPTION"))
                })
            
            try:
                response = requests.post(API_URL, json=payload, timeout=120)
                
                if response.status_code == 200:
                    predictions = response.json()
                    
                    for j, pred in enumerate(predictions):
                        original_row = chunk.iloc[j]
                        all_results.append({
                            "MATERIAL": original_row["MATERIAL"],
                            "MATERIAL_DESCRIPTION": original_row["MATERIAL_DESCRIPTION"],
                            "PRED_CATEGORY": pred.get("category"),
                            "PRED_FAMILY": pred.get("family"),
                            "PRED_GROUP": pred.get("group"),
                            "PRED_PBI_KEY": pred.get("pbi_key"),
                            "GROUP_OPTIONS": pred.get("group_options"),
                            "SOURCE": pred.get("source")
                        })
                    print(f" -> Processed chunk {i} to {i+len(chunk)}")
                else:
                    print(f"[ERROR] API returned {response.status_code} - {response.text}")

            except Exception as e:
                print(f"[ERROR] Chunk failed: {e}")
            
            # Rate limiting
            time.sleep(0.1)

        if all_results:
            save_predictions(pd.DataFrame(all_results))
            print(f"[SUCCESS] Finished. Saved {len(all_results)} items.")

    except Exception as e:
        print(f"[CRITICAL] Batch service failed: {e}")

if __name__ == "__main__":
    process_batch()