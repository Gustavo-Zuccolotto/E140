import time
import requests
import pandas as pd
from src.data_loader import load_data
from src import config

# Configuration
API_URL = f"http://localhost:{os.getenv('PORT', '8000')}/v1/predict"
POLLING_INTERVAL_SECONDS = 300  # 5 minutes

def process_batch():
    """
    Main execution loop:
    1. Loads data (SQL or Mock)
    2. Sends to API
    3. Saves results (Mock print for now)
    """
    print(f"[INFO] Starting batch check at {pd.Timestamp.now()}...")

    try:
        # Step 1: Load pending data
        # Authentication is handled inside load_data via config.py
        df = load_data()

        if df.empty:
            print("[INFO] No pending materials found.")
            return

        print(f"[INFO] Found {len(df)} items. Processing...")

        # Step 2: Iterate and Classify
        # In a real scenario, you might send bulk requests
        results = []
        for index, row in df.iterrows():
            payload = {
                "description": row.get("MATERIAL DESCRIPTION", ""),
                "vendor": row.get("VENDOR_NAME", "")
            }
            
            try:
                # Call the API running in the same container/network
                response = requests.post(API_URL, json=payload, timeout=10)
                if response.status_code == 200:
                    prediction = response.json()
                    results.append({
                        "MATERIAL": row["MATERIAL"],
                        "PREDICTED_CATEGORY": prediction.get("category")
                    })
            except Exception as e:
                print(f"[ERROR] Failed to classify item {row['MATERIAL']}: {e}")

        # Step 3: Save Results (Placeholder)
        # In production, this would be an UPDATE SQL query
        if results:
            print(f"[SUCCESS] Processed {len(results)} items.")
            print(pd.DataFrame(results).head())

    except Exception as e:
        print(f"[CRITICAL] Batch process failed: {e}")

if __name__ == "__main__":
    print("[SYSTEM] Starting Polling Service...")
    
    # Infinite loop to keep the container alive and working
    while True:
        process_batch()
        print(f"[SYSTEM] Sleeping for {POLLING_INTERVAL_SECONDS} seconds...")
        time.sleep(POLLING_INTERVAL_SECONDS)