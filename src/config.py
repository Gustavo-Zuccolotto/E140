import os

# Dynamically retrieve the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data Directories (Buffer)
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")

USE_MOCK_DATA = True
DATA_FILENAME = "Procurement Footprint Extraction.xlsx" 

# Model Artifacts Directory (Where trained weights and JSONs live)
MODEL_DIR = os.path.join(BASE_DIR, "model_artifacts")

# Ensure directories exist
os.makedirs(DATA_RAW, exist_ok=True)
os.makedirs(DATA_PROCESSED, exist_ok=True)



