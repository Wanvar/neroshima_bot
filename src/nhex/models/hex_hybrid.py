"""
nhex.models.hex_hybrid: Hybrid Directional Hex-GNN + Rel-Biased Transformer.

Each block mixes features through two parallel spatial branches before a shared
Pre-LN FFN:
  1. Local Directional Hex-GNN (`board.NEIGHBORS`, 6 direction-specific matrices
     `W_dir[0..5]`, gated nonlinear edge interactions, sum aggregation) -> gives
     instant 1-hop melee precision and strong sample efficiency from Epoch 1.
  2. Global Hex-Relation-Biased Attention (`board.REL[19, 19]` over fused SDPA) ->
     sees full straight ranged/piercing rays (dist 1..4), line-of-sight blockers,
     and the global `[CLS]` token in a single hop without expanding GNN edges.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import board, defs
from .rel_neuromer import N_SEQ_REL, _build_seq_rel_matrix


class HexHybridBlock(nn.Module):
    """Pre-LN dual-branch block: local directional HexGNN + global Rel-SDPA + FFN."""

    def __init__(
        self,
        d_model: int = 128,
        d_edge: int = 48,
        nhead: int = 8,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.d_edge = d_edge
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)

        # Branch A: Local directional 1-hop HexGNN
        self.W_dir = nn.Parameter(torch.empty(defs.N_DIRS, d_model, d_edge))
        self.b_dir = nn.Parameter(torch.zeros(defs.N_DIRS, d_edge))
        nn.init.xavier_uniform_(self.W_dir)
        self.W_self = nn.Linear(d_model, d_edge)
        self.W_gate = nn.Linear(d_edge, d_edge)
        self.W_local_out = nn.Linear(d_edge, d_model)

        # Branch B: Global Rel-Biased Attention (fused SDPA)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.rel_bias = nn.Parameter(torch.zeros(N_SEQ_REL, nhead))
        self.attn_out = nn.Linear(d_model, d_model)
        # LayerScale: keep initial global uniform-softmax noise small so local
        # directional GNN locks on immediately while global attention opens up
        # cleanly for ranged/piercing rays and [CLS].
        self.attn_scale = nn.Parameter(torch.full((d_model,), 0.1))

        self.drop1 = nn.Dropout(dropout)

        # Shared node/CLS FFN
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        seq: torch.Tensor,
        nbr_idx: torch.Tensor,
        valid_mask: torch.Tensor,
        seq_rel: torch.Tensor,
    ) -> torch.Tensor:
        # seq: [B, 20, D] where index 0 is [CLS] and 1..19 are hex cells 0..18
        bsz, seq_len, _ = seq.shape
        x = self.norm1(seq)

        # --- Branch A: Local 1-hop directional HexGNN on the 19 tiles ---
        x_tiles = x[:, 1:, :]                                    # [B, 19, D]
        x_nbr = x_tiles[:, nbr_idx, :]                           # [B, 19, 6, D]
        msg_nbr = torch.einsum("bndc,dco->bndo", x_nbr, self.W_dir) + self.b_dir
        msg_self = self.W_self(x_tiles).unsqueeze(2)             # [B, 19, 1, E]
        edge_h = F.gelu(msg_self + msg_nbr)
        edge_msg = edge_h * torch.sigmoid(self.W_gate(edge_h)) * valid_mask
        local_out = self.W_local_out(edge_msg.sum(dim=2))        # [B, 19, D]

        # --- Branch B: Global Rel-Biased SDPA on [CLS + 19 tiles] ---
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.nhead, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)                                    # [B, H, 20, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = self.rel_bias[seq_rel].permute(2, 0, 1).unsqueeze(0).to(q.dtype)
        attn_drop = self.dropout if self.training else 0.0
        g_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=attn_drop)
        g_out = g_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        global_out = self.attn_out(g_out) * self.attn_scale      # [B, 20, D]

        # Combine branches into residual (CLS gets global only; tiles get local + global)
        zero_cls = torch.zeros_like(local_out[:, :1, :])
        combined = global_out + torch.cat((zero_cls, local_out), dim=1)
        seq = seq + self.drop1(combined)

        # --- Shared FFN ---
        seq = seq + self.ffn(self.norm2(seq))
        return seq


class HexHybrid(nn.Module):
    """
    Hybrid HexGNN + RelAttention value network on `[Batch, 19, input_dim]`
    (or flattened `[Batch, 19 * input_dim]`) with a linear scalar output head.
    """

    def __init__(
        self,
        input_dim: int = 30,
        num_tiles: int = defs.N_CELLS,
        d_model: int = 128,
        d_edge: int = 48,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_tiles != defs.N_CELLS:
            raise ValueError(f"HexHybrid expects {defs.N_CELLS} hex cells, got {num_tiles}")

        self.input_dim = input_dim
        self.num_tiles = num_tiles
        self.d_model = d_model

        # Constant graph & relation buffers from nhex.board
        nbr_np = board.NEIGHBORS.astype("int64")
        valid_np = (nbr_np >= 0).astype("float32")
        self.register_buffer("nbr_idx", torch.from_numpy(nbr_np.clip(min=0)), persistent=False)
        self.register_buffer(
            "valid_mask",
            torch.from_numpy(valid_np).view(1, defs.N_CELLS, defs.N_DIRS, 1),
            persistent=False,
        )
        self.register_buffer("seq_rel", _build_seq_rel_matrix(), persistent=False)

        # No absolute pos_embedding: both HexGNN (valid_mask + W_dir) and RelAttention
        # (board.REL) are translation-invariant across all 19 hexes!
        self.tile_embedding = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        self.layers = nn.ModuleList(
            [
                HexHybridBlock(
                    d_model=d_model,
                    d_edge=d_edge,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.node_readout = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.shape[0], self.num_tiles, self.input_dim)

        bsz = x.shape[0]
        x_emb = self.tile_embedding(x)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat((cls_tokens, x_emb), dim=1)

        for layer in self.layers:
            seq = layer(seq, self.nbr_idx, self.valid_mask, self.seq_rel)

        out = self.final_norm(seq)
        x_cls = out[:, 0, :]
        r = self.node_readout(out[:, 1:, :])
        r_mean = r.mean(dim=1)
        r_max = r.max(dim=1).values
        return self.head(torch.cat((x_cls, r_mean, r_max), dim=1))
