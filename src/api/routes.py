import pandas as pd
from fastapi import FastAPI, BackgroundTasks, HTTPException, Response
from pydantic import BaseModel
from typing import List, Optional

from src import config
from src.model_engine import NidecModelEngine
from src.data_loader import load_data, save_predictions


app = FastAPI(
    title="Nidec AI Classifier API",
    description="API for automatic material classification (Airflow orchestrated)",
    version="3.3.0"
)

# Global engine instance
engine: Optional[NidecModelEngine] = None


# ---------- SCHEMAS ----------

class PredictItem(BaseModel):
    description: str
    vendor: Optional[str] = ""
    site: Optional[str] = ""


class PredictRequest(BaseModel):
    items: List[PredictItem]


class TriggerRequest(BaseModel):
    mode: str = "DEFAULT"  # DEFAULT (scheduled) | SHEETS (manual)


# ---------- STARTUP ----------

@app.on_event("startup")
def startup_event():
    global engine
    try:
        print("[API] Initializing engine...")
        engine = NidecModelEngine()
        print("[API] Engine ready.")
    except Exception as e:
        print(f"[CRITICAL] Engine failed to load: {e}")


# ---------- PIPELINE ----------

def run_pipeline_logic(mode: str = "DEFAULT"):
    """Runs the full pipeline: load, predict, save."""
    print(f"[PIPELINE] Job started. Mode: {mode}")

    df_model, df_history = load_data(mode=mode)

    if df_model.empty:
        print("[PIPELINE] No items to process.")
        return

    if not engine:
        print("[ERROR] Engine not loaded.")
        return

    items = [
        {
            "description": str(row.get("MATERIAL_DESCRIPTION", "")),
            "vendor": str(row.get("VENDOR_NAME", "")),
            "site": str(row.get("SITE_NAME", ""))
        }
        for _, row in df_model.iterrows()
    ]

    print(f"[PIPELINE] Sending {len(items)} items to AI...")
    predictions = engine.predict_batch(items)

    df_preds = pd.DataFrame(predictions)
    df_preds.columns = [c.upper() for c in df_preds.columns]
    df_preds.index = df_model.index

    for col in df_preds.columns:
        df_model[col] = df_preds[col]

    df_model["STRATEGY"] = df_model["STRATEGY"].fillna("Hybrid_V3_Translated")

    df_final = pd.concat([df_model, df_history], ignore_index=True)
    save_predictions(df_final, mode=mode)

    print("[PIPELINE] Job finished.")


# ---------- ROUTES ----------

@app.get("/", tags=["Status"])
def root():
    return {
        "system": "Nidec AI Classifier",
        "status": "Online",
        "engine_loaded": engine is not None,
        "mode": "Headless (Airflow controlled)"
    }


@app.get("/health", tags=["Status"])
def health_check():
    if not engine:
        return Response(status_code=503, content="Initializing...")
    return {"status": "healthy"}


@app.post("/trigger", tags=["Orchestration"])
def trigger_pipeline(request: TriggerRequest, background_tasks: BackgroundTasks):
    if not engine:
        raise HTTPException(status_code=503, detail="System is initializing")

    background_tasks.add_task(run_pipeline_logic, request.mode)

    return {
        "status": "Accepted",
        "message": f"Pipeline started in {request.mode} mode.",
        "execution": "Background task"
    }


@app.post("/predict", tags=["Inference"])
def predict_direct(request: PredictRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="System is initializing")

    items_data = [item.dict() for item in request.items]
    return engine.predict_batch(items_data)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

