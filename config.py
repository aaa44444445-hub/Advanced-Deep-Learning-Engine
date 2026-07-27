import os
from dataclasses import dataclass, field
from typing import Tuple

@dataclass
class ModelConfig:
    input_dim: int = 64
    hidden_dim: int = 128
    num_heads: int = 4
    num_classes: int = 5
    num_layers: int = 2
    dropout_rate: float = 0.2
    sequence_length: int = 16

@dataclass
class TrainingConfig:
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 10
    warmup_epochs: int = 2
    precision: str = "16-mixed"  # Mixed precision (AMP)
    tracker: str = "mlflow"      # "wandb" or "mlflow" or "tensorboard"
    project_name: str = "production-ai-attention"

@dataclass
class ExportConfig:
    onnx_path: str = "deployment/model.onnx"
    opset_version: int = 14
    dynamic_axes: dict = field(default_factory=lambda: {
        "input": {0: "batch_size", 1: "sequence_length"},
        "output": {0: "batch_size"}
    })

@dataclass
class SystemConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

config = SystemConfig()
