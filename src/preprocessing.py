import re
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from src import config

def clean_text(text):
    """
    Sanitizes raw text for the AI model.
    1. Converts to lowercase.
    2. Replaces engineering symbols (φ, ø, ±) with text equivalents.
    3. Removes non-alphanumeric noise but keeps numbers and basic punctuation.
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    
    # Specific Engineering/Procurement replacements
    text = text.replace('φ', ' diameter ')
    text = text.replace('ø', ' diameter ')
    text = text.replace('±', ' plus minus ')
    text = text.replace('"', ' inch ')
    
    # Keep only letters, numbers, spaces, dots and hyphens
    # Removes weird characters like ™, ®, @, #, etc.
    text = re.sub(r'[^a-z0-9\s\.\-]', ' ', text)
    
    # Remove extra whitespace (e.g., "  " -> " ")
    return re.sub(r'\s+', ' ', text).strip()

def create_input_features(df):
    """
    Feature Engineering:
    Combines SITE + VENDOR + DESCRIPTION into a single context string.
    
    Structure: "[SITE] [VENDOR] [DESCRIPTION]"
    Example: "manaus wurth parafuso sextavado"
    """
    print("   -> Creating input features (Site + Vendor + Description)...")
    
    def _combine(row):
    
        site = str(row.get('SITE', ''))
   
        vendor = str(row.get('VENDOR LOCAL NAME', ''))
  
        desc = str(row.get('COMPONENT DESCRIPTION', '')) 
        
        # 4. Limpa e concatena tudo
        # O clean_text vai garantir que 'JVL' e 'jvl' sejam iguais
        site_clean = clean_text(site)
        vendor_clean = clean_text(vendor)
        desc_clean = clean_text(desc)
        
        # Resultado final: "jvl wurth parafuso sextavado 10mm"
        return f"{site_clean} {vendor_clean} {desc_clean}"

    # Retorna a lista de textos prontos
    return df.apply(_combine, axis=1).tolist()

def encode_labels(df, target_column='CATEGORY'):
    """
    Utility helper for single column encoding (if needed).
    Note: The multi-target encoding is currently happening in train_pipeline.py
    """
    print(f"   -> Encoding target labels: {target_column}...")
    
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(df[target_column].astype(str))
    
    artifact_path = os.path.join(config.MODEL_DIR, "label_encoder.joblib")
    joblib.dump(encoder, artifact_path)
    
    return encoded_labels, encoder