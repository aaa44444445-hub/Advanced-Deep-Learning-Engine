import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Tuple, Optional, Dict, Any

class TransformerAttentionBlock(nn.Module):
    """
    State-of-the-Art Attention Block using PyTorch MultiheadAttention,
    Layer Normalization, and Residual (Skip) Connections.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super(TransformerAttentionBlock, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        
        # Built-in PyTorch MultiheadAttention supporting batch_first
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-Forward Subnetwork
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.dropout1 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, need_weights: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Residual Connection 1: Pre-LN Multi-Head Self-Attention
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.mha(norm_x, norm_x, norm_x, need_weights=need_weights, average_attn_weights=True)
        x = x + self.dropout1(attn_out)
        
        # Residual Connection 2: Pre-LN Feed-Forward Network
        x = x + self.ffn(self.norm2(x))
        
        return x, attn_weights

class ProductionTransformerModule(pl.LightningModule):
    """
    Production-ready PyTorch Lightning Module encapsulating the neural net architecture,
    weight initialization, training/validation step definitions, and optimizer scheduler setup.
    """
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_classes: int = 5,
        num_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        t_0: int = 5,
        t_mult: int = 2
    ):
        super(ProductionTransformerModule, self).__init__()
        self.save_hyperparameters()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Stack of Attention Blocks with Skip Connections
        self.blocks = nn.ModuleList([
            TransformerAttentionBlock(d_model=hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
        # Advanced Weight Initialization (Kaiming / Xavier)
        self._init_weights()

    def _init_weights(self):
        """Applies Xavier Uniform initialization to attention and Kaiming Normal to FC layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    nn.init.constant_(m.in_proj_bias, 0.0)
                nn.init.xavier_uniform_(m.out_proj.weight)
                if m.out_proj.bias is not None:
                    nn.init.constant_(m.out_proj.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Input shape: (Batch_Size, Sequence_Length, Input_Dim)
        x = self.input_projection(x)
        
        last_attn_weights = None
        for block in self.blocks:
            x, attn_weights = block(x, need_weights=return_attention)
            if attn_weights is not None:
                last_attn_weights = attn_weights

        # Global Average Pooling across Sequence Length dimension
        x_pooled = x.mean(dim=1)
        x_pooled = self.final_norm(x_pooled)
        logits = self.classifier(x_pooled)
        
        if return_attention:
            return logits, last_attn_weights
        return logits

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        inputs, targets = batch
        logits = self(inputs)
        loss = F.cross_entropy(logits, targets)
        acc = (logits.argmax(dim=-1) == targets).float().mean()
        
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        inputs, targets = batch
        logits = self(inputs)
        loss = F.cross_entropy(logits, targets)
        acc = (logits.argmax(dim=-1) == targets).float().mean()
        
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_acc", acc, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configures AdamW optimizer alongside CosineAnnealingWarmRestarts scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.hparams.t_0,
            T_mult=self.hparams.t_mult,
            eta_min=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1
            }
        }
