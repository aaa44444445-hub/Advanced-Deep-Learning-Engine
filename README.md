Production-Grade MLOps & Deep Learning Architecture

 Overview
A comprehensive, production-ready Machine Learning Operations (MLOps) pipeline. This project demonstrates the full lifecycle of a deep learning model, from dynamic configuration and mixed-precision training using PyTorch Lightning, to ONNX model exportation, and finally, serving via a high-performance FastAPI backend.

 Architectural Highlights
*   **Modular Pipeline Design:** Clean separation of concerns with dedicated modules for `api`, `deployment`, and `training`, orchestrated by a centralized `run_demo.py` runner.
*   **Explainable AI (XAI) Integration:** Features a dedicated `/explain` API endpoint that extracts and returns attention map matrices, ensuring model interpretability in production environments[cite: 15].
*   **Advanced Deployment (ONNX):** Automated model export to ONNX format utilizing dynamic axes (batch size and sequence length) for highly optimized, scalable inference[cite: 16].
*   **Robust Configuration Management:** Uses Python `dataclasses` to strictly type and manage Model, Training, and Export configurations (`16-mixed` precision, `mlflow`/`wandb` trackers)[cite: 16, 17].
*   **Automated Verification:** The pipeline includes built-in verification steps to test ONNX model integrity and validate FastAPI endpoints (`/health`, `/predict`, `/explain`) via `TestClient` before deployment[cite: 15].

## 🛠️ Tech Stack & Dependencies
*   **Deep Learning:** PyTorch (>=2.0.0), PyTorch Lightning[cite: 17]
*   **Model Serving & Export:** ONNX, ONNX Runtime, FastAPI, Uvicorn, Pydantic[cite: 17]
*   **Experiment Tracking:** MLflow, Weights & Biases (W&B)[cite: 16, 17]
*   **Data Handling & Visualization:** NumPy, Matplotlib, Seaborn[cite: 17]

 Project Structure
```text
production_ai_system/
├── api/                  # FastAPI application and endpoints routes
├── deployment/           # ONNX export logic and model verification
├── models/               # Serialized model artifacts (.onnx, .pt)
├── training/             # PyTorch Lightning engine and training loops
├── config.py             # Centralized typed configurations (Dataclasses)
├── run_demo.py           # Master execution script for the end-to-end pipeline
└── requirements.txt      # Project dependencies
