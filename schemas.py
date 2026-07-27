from pydantic import BaseModel, Field
from typing import List, Optional

class PredictionRequest(BaseModel):
    sequence: List[List[float]] = Field(
        ...,
        description="Nested 2D list of shape (sequence_length, input_dim)",
        example=[[0.1] * 64] * 16
    )

class PredictionResponse(BaseModel):
    predicted_class: int
    probabilities: List[float]
    inference_time_ms: float
    status: str = "success"

class ExplainResponse(BaseModel):
    predicted_class: int
    probabilities: List[float]
    attention_map: List[List[float]]
    status: str = "success"

class HealthResponse(BaseModel):
    status: str
    onnx_loaded: bool
    pytorch_device: str
