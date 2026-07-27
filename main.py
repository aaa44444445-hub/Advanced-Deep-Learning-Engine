import time
import os
import torch
import torch.nn.functional as F
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, status
from contextlib import asynccontextmanager

from api.schemas import PredictionRequest, PredictionResponse, ExplainResponse, HealthResponse
from models.architecture import ProductionTransformerModule
from config import config

# Global inference session holders
ort_session: ort.InferenceSession = None
pytorch_model: ProductionTransformerModule = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager to load ONNX / PyTorch models into memory on startup."""
    global ort_session, pytorch_model
    
    print(" [API] Loading AI Inference Engine...")
    onnx_path = config.export.onnx_path
    
    if os.path.exists(onnx_path):
        try:
            ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            print(f" [API] Loaded ONNX Runtime session from '{onnx_path}'. Acceleration enabled.")
        except Exception as e:
            print(f" [API] Failed to load ONNX: {e}. Falling back to PyTorch.")
            
    # Load PyTorch model for fallback & Attention XAI explanations
    pytorch_model = ProductionTransformerModule(
        input_dim=config.model.input_dim,
        hidden_dim=config.model.hidden_dim,
        num_heads=config.model.num_heads,
        num_classes=config.model.num_classes
    )
    pytorch_model.eval()
    print(" [API] PyTorch Model initialized and ready.")
    
    yield
    print(" [API] Shutting down Inference Engine...")

app = FastAPI(
    title="Production AI Inference System API",
    description="High-performance REST API serving state-of-the-art MultiheadAttention Transformer model with ONNX acceleration.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint monitoring server and engine status."""
    return HealthResponse(
        status="healthy",
        onnx_loaded=ort_session is not None,
        pytorch_device=str(pytorch_model.device) if pytorch_model else "none"
    )

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    High-speed inference endpoint using ONNX Runtime (or PyTorch fallback).
    """
    start_time = time.time()
    input_array = np.array([request.sequence], dtype=np.float32)
    
    # Shape validation
    if input_array.ndim != 3 or input_array.shape[2] != config.model.input_dim:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected input shape (1, seq_len, {config.model.input_dim}), got {input_array.shape}"
        )
        
    if ort_session is not None:
        # Accelerated ONNX Inference Path
        inputs = {ort_session.get_inputs()[0].name: input_array}
        logits = ort_session.run(None, inputs)[0][0]
    else:
        # PyTorch Fallback Path
        with torch.no_grad():
            tensor_in = torch.from_numpy(input_array)
            logits = pytorch_model(tensor_in)[0].numpy()
            
    # Softmax probabilities
    probs = F.softmax(torch.from_numpy(logits), dim=-1).tolist()
    predicted_class = int(np.argmax(logits))
    elapsed_ms = (time.time() - start_time) * 1000.0
    
    return PredictionResponse(
        predicted_class=predicted_class,
        probabilities=probs,
        inference_time_ms=round(elapsed_ms, 3)
    )

@app.post("/explain", response_model=ExplainResponse)
def explain(request: PredictionRequest):
    """
    Explainable AI (XAI) endpoint returning class predictions alongside Attention Maps.
    """
    input_array = np.array([request.sequence], dtype=np.float32)
    tensor_in = torch.from_numpy(input_array)
    
    with torch.no_grad():
        logits, attn_weights = pytorch_model(tensor_in, return_attention=True)
        
    logits_np = logits[0].numpy()
    probs = F.softmax(torch.from_numpy(logits_np), dim=-1).tolist()
    predicted_class = int(np.argmax(logits_np))
    
    attn_matrix = attn_weights[0].numpy().tolist() if attn_weights is not None else []
    
    return ExplainResponse(
        predicted_class=predicted_class,
        probabilities=probs,
        attention_map=attn_matrix
    )
