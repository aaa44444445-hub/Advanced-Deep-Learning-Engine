import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, MLFlowLogger, WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from models.architecture import ProductionTransformerModule
from training.callbacks import AttentionMapCallback
from config import SystemConfig, config as default_config

def generate_synthetic_data(num_samples: int, seq_len: int, input_dim: int, num_classes: int):
    """Generates synthetic sequence data for training validation."""
    x = torch.randn(num_samples, seq_len, input_dim)
    # Target class derived from sequence features sum
    y = (x.sum(dim=(1, 2)) % num_classes).long()
    return TensorDataset(x, y)

def run_training_pipeline(cfg: SystemConfig = default_config) -> ProductionTransformerModule:
    """
    Launches the professional training engine using PyTorch Lightning.
    Supports Mixed Precision (AMP), Cosine Annealing, Tracking, and XAI callbacks.
    """
    print("=" * 60)
    print(" [AI-ENGINE] Initializing Production Training Pipeline...")
    print("=" * 60)

    # 1. Dataset & DataLoaders
    train_dataset = generate_synthetic_data(500, cfg.model.sequence_length, cfg.model.input_dim, cfg.model.num_classes)
    val_dataset = generate_synthetic_data(100, cfg.model.sequence_length, cfg.model.input_dim, cfg.model.num_classes)
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False)

    # 2. Instantiate Lightning Module
    model = ProductionTransformerModule(
        input_dim=cfg.model.input_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_heads=cfg.model.num_heads,
        num_classes=cfg.model.num_classes,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout_rate,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay
    )

    # 3. Logger Configuration (WandB / MLflow / TensorBoard)
    os.makedirs("logs", exist_ok=True)
    if cfg.training.tracker == "wandb":
        try:
            logger = WandbLogger(project=cfg.training.project_name, save_dir="logs")
        except Exception:
            logger = TensorBoardLogger("logs", name="production_ai")
    elif cfg.training.tracker == "mlflow":
        logger = MLFlowLogger(experiment_name=cfg.training.project_name, save_dir="logs")
    else:
        logger = TensorBoardLogger("logs", name="production_ai")

    # 4. Callbacks
    sample_batch = next(iter(val_loader))[0][:2]
    attn_callback = AttentionMapCallback(sample_input=sample_batch)
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        filename="best_transformer-{epoch:02d}-{val_loss:.2f}",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # Determine hardware and precision
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    precision = cfg.training.precision if torch.cuda.is_available() else 32

    print(f" [AI-ENGINE] Running on Accelerator: '{accelerator}' with Precision: '{precision}'")

    # 5. PyTorch Lightning Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=accelerator,
        devices=1,
        precision=precision,
        logger=logger,
        callbacks=[attn_callback, checkpoint_callback, lr_monitor],
        enable_progress_bar=True,
        log_every_n_steps=5
    )

    # Execute Training
    trainer.fit(model, train_loader, val_loader)
    print(" [AI-ENGINE] Training completed successfully!")
    return model

if __name__ == "__main__":
    run_training_pipeline()
