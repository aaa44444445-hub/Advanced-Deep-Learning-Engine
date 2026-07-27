import os
import torch
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import seaborn as sns

class AttentionMapCallback(pl.Callback):
    """
    Extracts, visualizes, and logs Attention Maps (Heatmaps) at the end of validation epochs
    to achieve Explainable AI (XAI) transparency.
    """
    def __init__(self, sample_input: torch.Tensor, output_dir: str = "artifacts/attention_maps"):
        super().__init__()
        self.sample_input = sample_input
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        # Ensure model is in eval mode for attention extraction
        pl_module.eval()
        device = pl_module.device
        sample = self.sample_input.to(device)
        
        with torch.no_grad():
            _, attn_weights = pl_module(sample, return_attention=True)
            
        if attn_weights is not None:
            # Extract first sample's attention matrix
            attn_matrix = attn_weights[0].cpu().numpy()
            
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(attn_matrix, annot=False, cmap="viridis", ax=ax)
            ax.set_title(f"Attention Map (Epoch {trainer.current_epoch})")
            ax.set_xlabel("Key Sequence Index")
            ax.set_ylabel("Query Sequence Index")
            
            save_path = os.path.join(self.output_dir, f"attention_epoch_{trainer.current_epoch}.png")
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close(fig)
            
            # Log image to WandB / MLflow logger if present
            if trainer.logger:
                if hasattr(trainer.logger.experiment, "log_image"):
                    trainer.logger.experiment.log_image(
                        key="Attention Map", 
                        images=[save_path], 
                        caption=[f"Epoch {trainer.current_epoch}"]
                    )
                elif hasattr(trainer.logger.experiment, "log_artifact"):
                    trainer.logger.experiment.log_artifact(save_path)
