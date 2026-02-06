import pandas as pd
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from src import config
from src.model_engine import NidecModelEngine
from src.data_loader import load_data, save_predictions

app = FastAPI(title="Nidec AI Cloud Service", version="3.0.0")

# Global engine instance (singleton per container)
engine = None


# --- API SCHEMAS ---
class PredictItem(BaseModel):
    description: str
    vendor: Optional[str] = ""
    site: Optional[str] = ""


class PredictRequest(BaseModel):
    items: List[PredictItem]


@app.on_event("startup")
def startup_event():
    """Loads the model engine at container startup."""
    global engine
    try:
        print("[API] Initializing engine...")
        engine = NidecModelEngine()
        print("[API] Engine ready.")
    except Exception as e:
        print(f"[CRITICAL] Engine failed to load: {e}")


@app.post("/predict")
def predict_direct(request: PredictRequest):
    """Synchronous prediction endpoint (local tests / direct calls)."""
    if not engine:
        raise HTTPException(status_code=503, detail="Engine not ready")

    items_data = [item.dict() for item in request.items]
    print(f"[API] Received {len(items_data)} items.")

    return engine.predict_batch(items_data)


def run_pipeline():
    """Background batch pipeline."""
    print("[PIPELINE] Started.")

    df_model, df_history = load_data()

    if df_model.empty:
        print("[PIPELINE] No new items.")
        save_predictions(df_history)
        return

    items = [
        {
            "description": str(row.get("MATERIAL_DESCRIPTION", "")),
            "vendor": str(row.get("VENDOR_NAME", "")),
            "site": str(row.get("SITE_NAME", ""))
        }
        for _, row in df_model.iterrows()
    ]

    if not engine:
        print("[ERROR] Engine not loaded.")
        return

    predictions = engine.predict_batch(items)

    df_preds = pd.DataFrame(predictions)
    df_preds.columns = [c.upper() for c in df_preds.columns]
    df_preds.index = df_model.index

    for col in df_preds.columns:
        if col in df_model.columns:
            df_model[col] = df_preds[col]

    df_model["STRATEGY"] = df_model["STRATEGY"].fillna("AI_HYBRID_V2")

    df_final = pd.concat([df_model, df_history], ignore_index=True)
    save_predictions(df_final)

    print("[PIPELINE] Finished.")


@app.post("/trigger")
def trigger_pipeline(background_tasks: BackgroundTasks):
    """Triggers the background pipeline asynchronously."""
    if not engine:
        raise HTTPException(status_code=503, detail="System initializing")

    background_tasks.add_task(run_pipeline)
    return {"status": "Job started"}


@app.get("/health")
def health_check():
    """Health probe endpoint."""
    return {"status": "healthy" if engine else "loading"}
