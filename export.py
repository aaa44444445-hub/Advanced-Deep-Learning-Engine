import os
import torch
import numpy as np
import onnx
import onnxruntime as ort
from typing import Tuple

from models.architecture import ProductionTransformerModule
from config import SystemConfig, config as default_config

def export_model_to_onnx(model: torch.nn.Module, cfg: SystemConfig = default_config) -> str:
    """
    Exports PyTorch / Lightning Module to ONNX format with dynamic axis configurations for high-speed inference.
    """
    model.eval()
    os.makedirs(os.path.dirname(cfg.export.onnx_path), exist_ok=True)
    
    # Dummy input representing (Batch_Size, Sequence_Length, Input_Dim)
    dummy_input = torch.randn(1, cfg.model.sequence_length, cfg.model.input_dim)
    
    print(f" [ONNX-EXPORT] Exporting model to: '{cfg.export.onnx_path}'...")
    
    torch.onnx.export(
        model,
        dummy_input,
        cfg.export.onnx_path,
        export_params=True,
        opset_version=cfg.export.opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=cfg.export.dynamic_axes
    )
    
    print(f" [ONNX-EXPORT] Model successfully exported to '{cfg.export.onnx_path}'.")
    return cfg.export.onnx_path

def verify_onnx_model(onnx_path: str, model: torch.nn.Module, cfg: SystemConfig = default_config) -> bool:
    """
    Verifies ONNX model structure using ONNX checker and compares inference outputs between PyTorch and ONNX Runtime.
    """
    print(" [ONNX-VERIFY] Checking ONNX model graph structure...")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(" [ONNX-VERIFY] ONNX graph check passed successfully!")
    
    # Compare numerical outputs
    model.eval()
    test_input = torch.randn(4, cfg.model.sequence_length, cfg.model.input_dim)
    
    with torch.no_grad():
        torch_output = model(test_input).numpy()
        
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_inputs = {session.get_inputs()[0].name: test_input.numpy()}
    ort_output = session.run(None, ort_inputs)[0]
    
    max_diff = np.max(np.abs(torch_output - ort_output))
    print(f" [ONNX-VERIFY] Maximum Output Difference (PyTorch vs ONNXRuntime): {max_diff:.6e}")
    
    is_valid = max_diff < 1e-4
    if is_valid:
        print(" [ONNX-VERIFY] Verification SUCCESS! ONNX runtime outputs match PyTorch within tolerance.")
    else:
        print(" [ONNX-VERIFY] WARNING: Output difference exceeded threshold.")
        
    return is_valid

if __name__ == "__main__":
    from models.architecture import ProductionTransformerModule
    m = ProductionTransformerModule()
    path = export_model_to_onnx(m)
    verify_onnx_model(path, m)
