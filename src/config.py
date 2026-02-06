import os
from dotenv import load_dotenv
load_dotenv()

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Cloud Run Volume Mount Path (The Bucket)
BUCKET_MOUNT_PATH = "/app/model_artifacts"

# Dynamic Path Assignment
if os.path.exists(BUCKET_MOUNT_PATH):
    print("[CONFIG] Cloud Run environment detected. Using Bucket storage.")
    # Map all data folders to the bucket root (Artefatos Pesados + Excels)
    DATA_RAW = BUCKET_MOUNT_PATH
    DATA_PROCESSED = BUCKET_MOUNT_PATH
    MODELS_DIR = BUCKET_MOUNT_PATH
else:
    print("[CONFIG] Local environment detected.")
    DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
    DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
    MODELS_DIR = os.getenv("MODELS_DIR", os.path.join(BASE_DIR, "src", "model_artifacts"))

# --- Resources Path (A PEÇA QUE FALTAVA) ---
# O maps_weighted.json viaja junto com o código (src/resources), 
# então ele fica no BASE_DIR, independente se é Cloud Run ou Local.
RESOURCES_DIR = os.path.join(BASE_DIR, "src", "resources")

# --- General Configuration ---
# Force True to ensure it reads Excel files from the Bucket instead of BigQuery
USE_MOCK_DATA = True 

# --- BigQuery Configuration ---
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "nidec-ga")

# --- Debug Log ---
print(f"--- CONFIG ---")
print(f" -> MODELS_DIR (Heavy): {MODELS_DIR}")
print(f" -> RESOURCES_DIR (Logic): {RESOURCES_DIR}")
print(f"----------------")




