import re
import pandas as pd
from deep_translator import GoogleTranslator
from src import config

# Global cache to optimize batch processing and reduce API calls
translation_cache = {}

def contains_asian_chars(text):
    """Detects Chinese/Japanese/Korean Unicode characters."""
    return bool(re.search(r'[\u4e00-\u9fff]', text))

def translate_text(text):
    """Translates text to English if Asian characters are found."""
    if not isinstance(text, str) or not text.strip():
        return ""
        
    if text in translation_cache:
        return translation_cache[text]

    if contains_asian_chars(text):
        try:
            # Attempt translation to English
            translated = GoogleTranslator(source='auto', target='en').translate(text)
            translation_cache[text] = translated
            return translated
        except Exception:
            # Fallback to original text if offline or API error
            return text
            
    return text

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # 1. Auto-translate if needed (Fix for CJK inputs)
    text = translate_text(text)
    
    text = text.lower()
    
    # Standardize engineering symbols
    text = text.replace('φ', ' diameter ')
    text = text.replace('ø', ' diameter ')
    text = text.replace('±', ' plus minus ')
    
    # 2. Final sanitization (keep alphanumeric, dots, hyphens)
    text = re.sub(r'[^\w\s\.\-]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def create_input_features(df):
    def _combine(row):
        desc = str(row.get('MATERIAL_DESCRIPTION', '')) 
        return clean_text(desc)

    return df.apply(_combine, axis=1).tolist()
