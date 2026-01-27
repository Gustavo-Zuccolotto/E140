import os
from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "src", "model_artifacts")

# --- General Configuration ---
# Set to 'True' to use Excel files, 'False' to connect to BigQuery
USE_MOCK_DATA = os.getenv("USE_MOCK_DATA", "True").lower() == "true"

# --- BigQuery Configuration ---
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "nidec-ga")




