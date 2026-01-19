from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.preprocessing import clean_text
# Import the Mock. In the future, replace this import with the real model engine.
from src.api.inference_mock import NidecClassifierWrapper 
# from src.model_engine import NidecClassifierWrapper (Future replacement)

app = FastAPI(title="Nidec AI Classifier", version="1.0.0")

# Initialize the model (Mock) when the API starts
try:
    model = NidecClassifierWrapper()
except Exception as e:
    print(f"Fatal error loading model: {e}")
    model = None

# Define the JSON input format expected by the API
class ItemRequest(BaseModel):
    site: str
    vendor: str
    description: str

@app.get("/")
def home():
    return {"status": "online", "message": "Nidec Classifier API is running"}

@app.get("/health")
def health_check():
    """
    Health check endpoint for Docker/Kubernetes probes.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}

@app.post("/predict")
def predict_item(item: ItemRequest):
    """
    Main prediction endpoint. Receives item details and returns classification.
    """
    if not model:
        raise HTTPException(status_code=503, detail="Model unavailable")
        
    # Prepare the input text (concatenation logic)
    text_input = f"{item.site} {item.vendor} {item.description}"
    
    # Call the model (Mock)
    result = model.predict(text_input)
    
    return result