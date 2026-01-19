import random

class NidecClassifierWrapper:
    """
    Mock wrapper for the AI model to support API development.
    It simulates a valid response structure to test Docker and JSON integration.
    """
    def __init__(self):
        print("[MOCK] Loading simulated model into memory...")

    def predict(self, text):
        # Simulate processing time or logic if needed
        # Returns a fake response in the expected final format
        return {
            "prediction": {
                "group": "FIXADORES",
                "family": "PARAFUSOS",
                "category": "METALLICS"
            },
            "confidence": 0.98,
            "input_received": text,
            "model_version": "v0.0-mock"
        }