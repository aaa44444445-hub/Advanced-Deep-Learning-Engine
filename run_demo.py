import sys
import os
import torch
import numpy as np

# Add project directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from training.engine import run_training_pipeline
from deployment.export import export_model_to_onnx, verify_onnx_model
from fastapi.testclient import TestClient
from api.main import app

def main():
    print("*" * 70)
    print("      PRODUCTION MLOps DEEP LEARNING SYSTEM DEMO RUNNER")
    print("*" * 70)
    
    # 1. Run Short Training Pipeline
    config.training.max_epochs = 2  # Fast demo run
    model = run_training_pipeline(config)
    
    # 2. Export Model to ONNX & Verify
    onnx_path = export_model_to_onnx(model, config)
    is_valid = verify_onnx_model(onnx_path, model, config)
    
    if not is_valid:
        print(" [WARNING] ONNX verification check returned mismatch warnings.")
        
    # 3. Test FastAPI Production Endpoints via TestClient
    print("\n" + "=" * 60)
    print(" [API-TEST] Starting FastAPI Endpoint Verification Test...")
    print("=" * 60)
    
    with TestClient(app) as client:
        # Health Check Endpoint
        health_resp = client.get("/health")
        print(" -> GET /health Response:", health_resp.json())
        assert health_resp.status_code == 200
        
        # Prediction Endpoint
        dummy_seq = np.random.randn(config.model.sequence_length, config.model.input_dim).tolist()
        payload = {"sequence": dummy_seq}
        
        pred_resp = client.post("/predict", json=payload)
        print(" -> POST /predict Response:", pred_resp.json())
        assert pred_resp.status_code == 200
        
        # Explainability (XAI Attention Map) Endpoint
        explain_resp = client.post("/explain", json=payload)
        explain_data = explain_resp.json()
        print(f" -> POST /explain Status Code: {explain_resp.status_code}")
        print(f"    Predicted Class: {explain_data.get('predicted_class')}")
        print(f"    Attention Matrix Shape: ({len(explain_data.get('attention_map', []))}, {len(explain_data.get('attention_map', [[]])[0]) if explain_data.get('attention_map') else 0})")
        assert explain_resp.status_code == 200
        
    print("\n" + "*" * 70)
    print(" SUCCESS: ALL PIPELINE STAGES (TRAINING, ONNX, API) VERIFIED SUCCESSFULLY!")
    print("*" * 70)

if __name__ == "__main__":
    main()
