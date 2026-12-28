"""
nhex.models.hex_gnn: pure-PyTorch directional Graph Neural Network over the fixed
19-hex Neuroshima board, using exact neighbor & direction routing from `nhex.board`.

Why directional edge-conditioned message passing?
* In Neuroshima Hex, attacks are strictly directional: a neighbor at direction `d`
  only threatens node `i` if it attacks along `OPPOSITE[d]`.
* Isotropic GNNs (like standard GCNConv) blur all 6 neighbors together and average
  messages. Here each of the 6 hex directions has its own learned routing matrix
  `W_dir[d]`, combined with the receiver's state via a nonlinear edge transform
  and summed over valid neighbors (preserving exact total incoming damage).
* Because the 19-node topology is fixed across every board in a batch, neighbor
  gathering is a single coalesced tensor index on `[B, 19, D]` with zero PyG
  graph-batching overhead.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import board, defs


class HexGNNLayer(nn.Module):
    """Pre-LN directional message passing + node FFN update over 19 hex cells."""

    def __init__(
        self,
        d_model: int = 128,
        d_edge: int = 96,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_edge = d_edge

        self.norm1 = nn.LayerNorm(d_model)
        # Separate routing matrix per hex direction d in 0..5
        self.W_dir = nn.Parameter(torch.empty(defs.N_DIRS, d_model, d_edge))
        self.b_dir = nn.Parameter(torch.zeros(defs.N_DIRS, d_edge))
        nn.init.xavier_uniform_(self.W_dir)

        self.W_self = nn.Linear(d_model, d_edge)
        self.W_gate = nn.Linear(d_edge, d_edge)
        self.W_out = nn.Linear(d_edge, d_model)
        self.drop1 = nn.Dropout(dropout)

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
        h: torch.Tensor,
        nbr_idx: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Pre-LN directional neighbor message passing
        x = self.norm1(h)                                        # [B, 19, D]
        x_nbr = x[:, nbr_idx, :]                                 # [B, 19, 6, D]

        # Route each neighbor through its direction-specific matrix W_dir[d]
        msg_nbr = torch.einsum("bndc,dco->bndo", x_nbr, self.W_dir) + self.b_dir
        msg_self = self.W_self(x).unsqueeze(2)                   # [B, 19, 1, E]

        # Edge interaction (sender + receiver -> gated nonlinear message)
        edge_h = F.gelu(msg_self + msg_nbr)
        edge_msg = edge_h * torch.sigmoid(self.W_gate(edge_h))
        edge_msg = edge_msg * valid_mask                         # zero off-board edges

        # Sum over incoming directions (preserves total incoming damage)
        agg = edge_msg.sum(dim=2)                                # [B, 19, E]
        h = h + self.drop1(self.W_out(agg))

        # 2. Node state update FFN (e.g. accumulate damage / check survival)
        h = h + self.ffn(self.norm2(h))
        return h


class HexGNN(nn.Module):
    """
    Directional Hex-GNN value network operating on `[Batch, 19, input_dim]`
    (or flattened `[Batch, 19 * input_dim]`) with a linear scalar output head.
    """

    def __init__(
        self,
        input_dim: int = 30,
        num_tiles: int = defs.N_CELLS,
        d_model: int = 128,
        d_edge: int = 96,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_tiles != defs.N_CELLS:
            raise ValueError(f"HexGNN expects {defs.N_CELLS} hex cells, got {num_tiles}")

        self.input_dim = input_dim
        self.num_tiles = num_tiles
        self.d_model = d_model

        # Constant routing buffers derived directly from nhex.board.NEIGHBORS
        nbr_np = board.NEIGHBORS.astype("int64")
        valid_np = (nbr_np >= 0).astype("float32")
        nbr_clamped = nbr_np.clip(min=0)

        self.register_buffer("nbr_idx", torch.from_numpy(nbr_clamped), persistent=False)
        self.register_buffer(
            "valid_mask",
            torch.from_numpy(valid_np).view(1, defs.N_CELLS, defs.N_DIRS, 1),
            persistent=False,
        )

        self.node_embedding = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList(
            [
                HexGNNLayer(
                    d_model=d_model,
                    d_edge=d_edge,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Node-level readout before pooling + global linear head
        self.node_readout = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.shape[0], self.num_tiles, self.input_dim)

        h = self.node_embedding(x)
        for layer in self.layers:
            h = layer(h, self.nbr_idx, self.valid_mask)

        h = self.final_norm(h)
        r = self.node_readout(h)
        r_mean = r.mean(dim=1)
        r_max = r.max(dim=1).values
        return self.head(torch.cat((r_mean, r_max), dim=1))
