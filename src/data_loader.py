import pandas as pd
import os
# --- CORREÇÃO AQUI ---
from src import config  # Era 'import config', mas precisa vir de 'src'

def load_data():
    """
    Smart data loader: Acts as an abstraction layer for data ingestion.
    
    Logic:
    - If config.USE_MOCK_DATA is True: reads from the local 'data/raw' folder.
    - If config.USE_MOCK_DATA is False: connects to the corporate Data Lake.
    """
    
    # MOCK mode
    if config.USE_MOCK_DATA:
        local_path = os.path.join(config.DATA_RAW, config.DATA_FILENAME)
        print(f"[MOCK] Reading local file from: {local_path}")
        
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"File not found at {local_path}. Please place the file in 'data/raw/'")
            
        return pd.read_excel(local_path)

    # DATA LAKE mode 
    else:
        print(f"[LAKE] Connecting to Data Lake to download: {config.DATA_FILENAME}")
        pass
        
    