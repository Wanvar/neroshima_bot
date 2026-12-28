"""
nhex.models.neuromer: clean Transformer value network over the 19-hex board.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Neuromer(nn.Module):
    """
    Pre-LN Transformer encoder operating on a board sequence [Batch, 19, input_dim]
    (or flattened [Batch, 19 * input_dim]) with a learnable [CLS] token and a linear
    scalar output head.
    """

    def __init__(
        self,
        input_dim: int = 30,
        num_tiles: int = 19,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_tiles = num_tiles
        self.d_model = d_model

        self.tile_embedding = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Embedding(num_tiles + 1, d_model)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # Combine [CLS], max-pool, and mean-pool over the 19 tile tokens -> linear scalar head
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        self.register_buffer(
            "pos_indices",
            torch.arange(num_tiles + 1, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.shape[0], self.num_tiles, self.input_dim)

        batch_size = x.shape[0]
        x_emb = self.tile_embedding(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        seq = torch.cat((cls_tokens, x_emb), dim=1)
        seq = seq + self.pos_embedding(self.pos_indices)

        out = self.transformer(seq)
        x_cls = out[:, 0, :]
        tile_out = out[:, 1:, :]
        x_max = tile_out.max(dim=1).values
        x_mean = tile_out.mean(dim=1)

        combined = torch.cat((x_cls, x_max, x_mean), dim=1)
        return self.head(combined)
