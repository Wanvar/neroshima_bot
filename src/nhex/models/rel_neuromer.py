"""
nhex.models.rel_neuromer: Hex-Relation-Biased Transformer (Graphormer-style)
over the 19-hex Neuroshima board.

Combines:
* Exact pairwise hex geometry from `nhex.board.REL[19, 19]` (adjacent dirs 0..5,
  straight ranged rays at dist 2/3/4, corner offsets, self, other).
* Relative attention logit bias (`rel_bias`) + relative key/value projections
  (`rel_k`, `rel_v`), giving directional GNN-like inductive bias from Epoch 1
  while keeping global O(19^2) Transformer throughput and native line-of-sight
  support for future ranged attacks, modules, and hands.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import board, defs

# Sequence relation IDs for [CLS, cell_0, ..., cell_18] (len 20):
#   0..31 : board.REL[i, j] for tile-to-tile pairs
#   32    : CLS -> CLS
#   33    : CLS -> tile
#   34    : tile -> CLS
REL_CLS_SELF = board.N_REL
REL_CLS_TO_TILE = board.N_REL + 1
REL_TILE_TO_CLS = board.N_REL + 2
N_SEQ_REL = board.N_REL + 3


def _build_seq_rel_matrix() -> torch.Tensor:
    n = defs.N_CELLS + 1
    mat = torch.empty((n, n), dtype=torch.long)
    mat[0, 0] = REL_CLS_SELF
    mat[0, 1:] = REL_CLS_TO_TILE
    mat[1:, 0] = REL_TILE_TO_CLS
    mat[1:, 1:] = torch.from_numpy(board.REL.astype("int64"))
    return mat


class HexRelAttentionBlock(nn.Module):
    """Pre-LN Transformer layer with pairwise hex relation bias + relative K/V."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 8,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        # Pairwise relation parameters (tiny: N_SEQ_REL=35)
        self.rel_bias = nn.Parameter(torch.zeros(N_SEQ_REL, nhead))
        self.rel_k = nn.Parameter(torch.empty(N_SEQ_REL, nhead, self.d_head))
        self.rel_v = nn.Parameter(torch.empty(N_SEQ_REL, nhead, self.d_head))
        nn.init.normal_(self.rel_k, std=0.02)
        nn.init.normal_(self.rel_v, std=0.02)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, seq_rel: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D], seq_rel: [S, S]
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)

        qkv = self.qkv(h).view(bsz, seq_len, 3, self.nhead, self.d_head)
        q, k, v = qkv.unbind(dim=2)                              # each [B, S, H, Dh]
        q = q.transpose(1, 2)                                    # [B, H, S, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Standard scaled dot-product logits: [B, H, S, S]
        logits = torch.matmul(q, k.transpose(-2, -1))

        # Relative key term: q[b, h, i, d] * rel_k[rel[i, j], h, d] -> [B, H, S, S]
        rk = self.rel_k[seq_rel]                                 # [S, S, H, Dh]
        rel_logits = torch.einsum("bhid,ijhd->bhij", q, rk)

        # Pairwise scalar relation bias: [1, H, S, S]
        bias = self.rel_bias[seq_rel].permute(2, 0, 1).unsqueeze(0)

        logits = (logits + rel_logits) * self.scale + bias
        attn = F.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)

        # Value aggregation + relative value term
        out = torch.matmul(attn, v)                              # [B, H, S, Dh]
        rv = self.rel_v[seq_rel]                                 # [S, S, H, Dh]
        out = out + torch.einsum("bhij,ijhd->bhid", attn, rv)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.proj_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class RelNeuromer(nn.Module):
    """
    Hex-Relation-Biased Transformer value network operating on `[Batch, 19, input_dim]`
    (or flattened `[Batch, 19 * input_dim]`) with a linear scalar output head.
    """

    def __init__(
        self,
        input_dim: int = 30,
        num_tiles: int = defs.N_CELLS,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_tiles != defs.N_CELLS:
            raise ValueError(f"RelNeuromer expects {defs.N_CELLS} hex cells, got {num_tiles}")

        self.input_dim = input_dim
        self.num_tiles = num_tiles
        self.d_model = d_model

        self.tile_embedding = nn.Linear(input_dim, d_model)
        self.pos_embedding = nn.Embedding(num_tiles + 1, d_model)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        self.register_buffer("seq_rel", _build_seq_rel_matrix(), persistent=False)
        self.register_buffer(
            "pos_indices",
            torch.arange(num_tiles + 1, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        self.layers = nn.ModuleList(
            [
                HexRelAttentionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.shape[0], self.num_tiles, self.input_dim)

        bsz = x.shape[0]
        x_emb = self.tile_embedding(x)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat((cls_tokens, x_emb), dim=1)
        seq = seq + self.pos_embedding(self.pos_indices)

        for layer in self.layers:
            seq = layer(seq, self.seq_rel)

        out = self.final_norm(seq)
        x_cls = out[:, 0, :]
        tile_out = out[:, 1:, :]
        x_max = tile_out.max(dim=1).values
        x_mean = tile_out.mean(dim=1)
        return self.head(torch.cat((x_cls, x_max, x_mean), dim=1))
