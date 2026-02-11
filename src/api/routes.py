import pandas as pd
from fastapi import FastAPI, BackgroundTasks, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Optional

from src import config
from src.model_engine import NidecModelEngine
from src.data_loader import load_data, save_predictions

app = FastAPI(
    title="Smart Item Categorization",
    version="3.2.1"
)

# Global engine instance
engine: Optional[NidecModelEngine] = None


# ---------- DASHBOARD HTML ----------

html_dashboard = """
<!DOCTYPE html>
<html>
<head>
    <title>Nidec AI Controller</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: 'Segoe UI', sans-serif; text-align: center; padding-top: 50px; background-color: #f0f2f5; }
        .card { background: white; padding: 40px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); display: inline-block; max-width: 400px; width: 90%; }
        h1 { color: #1a73e8; margin-bottom: 10px; }
        p { color: #5f6368; margin-bottom: 30px; }

        button {
            background-color: #34a853;
            color: white;
            padding: 15px 32px;
            font-size: 16px;
            font-weight: bold;
            border: none;
            border-radius: 50px;
            cursor: pointer;
            transition: transform 0.2s, background-color 0.2s;
            box-shadow: 0 2px 5px rgba(0,0,0,0.2);
        }
        button:hover { background-color: #2d9147; transform: scale(1.05); }
        button:active { transform: scale(0.95); }
        button:disabled { background-color: #cccccc; cursor: not-allowed; transform: none; }

        #status { margin-top: 25px; font-weight: 500; color: #333; min-height: 24px; }
        .logs-link { display: block; margin-top: 20px; color: #1a73e8; text-decoration: none; font-size: 14px; }
        .logs-link:hover { text-decoration: underline; }
    </style>
</head>
<body>
    <div class="card">
        <h1> Nidec - Smart Item Categorization</h1>
        <p>Automatic Material Classifier</p>

        <button id="btn" onclick="startJob()">▶ START NOW</button>

        <div id="status">Ready.</div>

        <a href="https://console.cloud.google.com/run" target="_blank" class="logs-link">
            View logs on Google Cloud ↗
        </a>
    </div>

    <script>
        async function startJob() {
            const btn = document.getElementById("btn");
            const status = document.getElementById("status");

            btn.disabled = true;
            btn.innerText = " Sending...";
            status.innerText = "Contacting server...";
            status.style.color = "#5f6368";

            try {
                const response = await fetch('/manual-start');

                if (response.ok) {
                    const data = await response.json();
                    status.innerText = " " + data.message;
                    status.style.color = "green";
                    btn.innerText = "✔ Started";
                } else {
                    status.innerText = "Server error.";
                    status.style.color = "red";
                    btn.innerText = "Error";
                }
            } catch {
                status.innerText = " Connection error.";
                status.style.color = "red";
            } finally {
                setTimeout(() => {
                    btn.disabled = false;
                    btn.innerText = "▶ START NOW";
                }, 5000);
            }
        }
    </script>
</body>
</html>
"""


# ---------- SCHEMAS ----------

class PredictItem(BaseModel):
    description: str
    vendor: Optional[str] = ""
    site: Optional[str] = ""


class PredictRequest(BaseModel):
    items: List[PredictItem]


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

def run_pipeline_logic():
    print("[PIPELINE] Job started.")

    df_model, df_history = load_data()

    if df_model.empty:
        print("[PIPELINE] No new items.")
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
    save_predictions(df_final)

    print("[PIPELINE] Job finished.")


# ---------- ROUTES ----------

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return html_dashboard


@app.get("/manual-start")
def manual_start(background_tasks: BackgroundTasks):
    if not engine:
        raise HTTPException(status_code=503, detail="System initializing")

    background_tasks.add_task(run_pipeline_logic)
    return {"status": "Started", "message": "Process started. Check logs."}


@app.post("/predict")
def predict_direct(request: PredictRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Engine loading")

    items_data = [item.dict() for item in request.items]
    return engine.predict_batch(items_data)


@app.post("/trigger")
def trigger_pipeline(background_tasks: BackgroundTasks):
    if not engine:
        raise HTTPException(status_code=503, detail="Engine loading")

    background_tasks.add_task(run_pipeline_logic)
    return {"status": "Started"}


@app.get("/health")
def health_check():
    return {"status": "healthy" if engine else "loading"}
