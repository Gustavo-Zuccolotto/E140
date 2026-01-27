import os
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from src import config
from src.model_engine import NidecModelEngine

app = FastAPI(title="Nidec AI Classifier", version="1.1.0")

# Global Engine Instance
engine = None

@app.on_event("startup")
def startup_event():
    global engine
    try:
        engine = NidecModelEngine()
    except Exception as e:
        print(f"FATAL: Failed to load AI Engine: {e}")

# Pydantic Model for Input Validation
class ItemRequest(BaseModel):
    site: str
    vendor: str
    description: str

@app.get("/health")
def health_check():
    """Kubernetes health probe endpoint."""
    if engine is None: 
        raise HTTPException(status_code=503, detail="System initializing")
    return {"status": "healthy"}

@app.post("/predict")
def predict_single(item: ItemRequest):
    """Legacy endpoint for single item prediction."""
    if not engine: raise HTTPException(status_code=503)
    
    # Wrap single item in a list to reuse batch logic
    result = engine.predict_batch([item.dict()])[0]
    return result

@app.post("/predict_batch")
def predict_batch(items: List[ItemRequest]):
    """
    High-Performance Endpoint.
    Accepts a list of items and processes them in parallel vectors.
    """
    if not engine: raise HTTPException(status_code=503)
    
    # Convert Pydantic models to list of dicts
    data = [item.dict() for item in items]
    return engine.predict_batch(data)

@app.get("/debug/download-report")
def download_report():
    """Endpoint to retrieve the Batch Service results (Mock Mode)."""
    file_path = os.path.join(config.DATA_PROCESSED, "ai_output_predictions.xlsx")
    if os.path.exists(file_path):
        return FileResponse(file_path, filename="results.xlsx")
    return {"status": "waiting", "message": "File not generated yet."}