"""
nhex.models.hex_hybrid_net: production-ready full-game Neuroshima Hex network
built on the validated HexHybrid backbone.

Compact default configuration (~600k parameters, 4 layers for 4 initiative levels):
  * d_model=96, d_edge=36, nhead=6 (1 head per hex direction, d_head=16),
    num_layers=4, dim_feedforward=192, d_policy_pair=48, value_dropout=0.10.

Performance features
--------------------
* Pure functional forward pass -> 100% compatible with CUDA Graphs.
* Built-in `enable_cuda_graphs()` collapses ~120 Windows WDDM kernel launches
  into a single CUDA Graph replay per batch bucket (dramatically accelerating
  both single-tree latency and parallel self-play throughput).
* Fast `infer_mcts()` path under `@torch.inference_mode()` returning only
  `(policy_logits, mcts_values)`.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import board, defs
from ..encode import full as encode_full

# --------------------------------------------------------------------------- #
# 28-token sequence layout & pairwise relation matrix
# --------------------------------------------------------------------------- #
IDX_GLOBAL = 0
IDX_BOARD_START = 1
IDX_BOARD_END = IDX_BOARD_START + defs.N_CELLS                 # 20
IDX_MY_HAND_START = IDX_BOARD_END                              # 20
IDX_MY_HAND_END = IDX_MY_HAND_START + defs.HAND_SIZE           # 23
IDX_OPP_HAND_START = IDX_MY_HAND_END                           # 23
IDX_OPP_HAND_END = IDX_OPP_HAND_START + defs.HAND_SIZE         # 26
IDX_MY_DECK = IDX_OPP_HAND_END                                 # 26
IDX_OPP_DECK = IDX_MY_DECK + 1                                 # 27
SEQ_LEN = IDX_OPP_DECK + 1                                     # 28

assert SEQ_LEN == 28

_GRP_GLOBAL = 0
_GRP_BOARD = 1
_GRP_MY_HAND = 2
_GRP_OPP_HAND = 3
_GRP_MY_DECK = 4
_GRP_OPP_DECK = 5


def _token_group(pos: int) -> int:
    if pos == IDX_GLOBAL:
        return _GRP_GLOBAL
    if IDX_BOARD_START <= pos < IDX_BOARD_END:
        return _GRP_BOARD
    if IDX_MY_HAND_START <= pos < IDX_MY_HAND_END:
        return _GRP_MY_HAND
    if IDX_OPP_HAND_START <= pos < IDX_OPP_HAND_END:
        return _GRP_OPP_HAND
    if pos == IDX_MY_DECK:
        return _GRP_MY_DECK
    return _GRP_OPP_DECK


def _build_full_seq_rel_matrix() -> tuple[torch.Tensor, int]:
    mat = torch.empty((SEQ_LEN, SEQ_LEN), dtype=torch.long)
    group_pair_id: dict[tuple[int, int, bool], int] = {}
    next_id = board.N_REL

    for i in range(SEQ_LEN):
        gi = _token_group(i)
        for j in range(SEQ_LEN):
            gj = _token_group(j)
            if gi == _GRP_BOARD and gj == _GRP_BOARD:
                mat[i, j] = int(board.REL[i - IDX_BOARD_START, j - IDX_BOARD_START])
                continue
            same_pos = (i == j) and gi in (_GRP_MY_HAND, _GRP_OPP_HAND)
            key = (gi, gj, same_pos)
            rid = group_pair_id.get(key)
            if rid is None:
                rid = next_id
                group_pair_id[key] = rid
                next_id += 1
            mat[i, j] = rid

    return mat, next_id


_FULL_SEQ_REL, N_FULL_SEQ_REL = _build_full_seq_rel_matrix()


class HexHybridOutput(NamedTuple):
    policy_logits: torch.Tensor   # [B, 482]
    wdl_logits: torch.Tensor      # [B, 3]  -> [win, draw, loss]
    hq_hp_pred: torch.Tensor      # [B, 2]  -> [my_final_hq_hp / 20, opp_final_hq_hp / 20]


class HexHybridTrainOutput(NamedTuple):
    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor
    hq_hp_pred: torch.Tensor
    battle_surv_logits: torch.Tensor | None = None  # v3 E1: [B, 19] per-hex survival
    battle_hq_pred: torch.Tensor | None = None      # v3 E1: [B, 2] immediate battle HQ dmg
    st_val_pred: torch.Tensor | None = None         # v3 E4: [B] short-term value
    opp_cell_logits: torch.Tensor | None = None     # v3 E5: [B, 20] opponent next cell/battle


# --------------------------------------------------------------------------- #
# Option B: Unordered Deck Gated Attention Set-Pool (shared tile_embedding)
# --------------------------------------------------------------------------- #
class DeckSetEncoder(nn.Module):
    def __init__(self, d_model: int = 96, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model

        my_base = encode_full.build_deck_tile_base_feats(owner_slot=0)
        opp_base = encode_full.build_deck_tile_base_feats(owner_slot=1)
        both_base = np.stack((my_base, opp_base), axis=0)
        self.register_buffer("deck_base_feats", torch.from_numpy(both_base), persistent=False)

        self.stat_proj = nn.Linear(encode_full.DECK_STAT_DIM, d_model)
        self.item_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.attn_scorer = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(
        self,
        deck_stats: torch.Tensor,
        tile_embedding: nn.Module,
    ) -> torch.Tensor:
        base_emb = tile_embedding(self.deck_base_feats).unsqueeze(0)  # [1, 2, K, D]
        stat_emb = self.stat_proj(deck_stats)                         # [B, 2, K, D]
        u = self.item_mlp(base_emb + stat_emb)                        # [B, 2, K, D]

        count_norm = deck_stats[..., 0]                               # [B, 2, K]
        present = count_norm > 0.0                                    # [B, 2, K]

        scores = self.attn_scorer(u).squeeze(-1).float()
        scores = scores.masked_fill(~present, -1e9)
        weights = F.softmax(scores, dim=-1) * present.float()
        weights = weights.to(u.dtype)

        attn_pool = torch.einsum("bdk,bdkc->bdc", weights, u)
        count_pool = torch.einsum("bdk,bdkc->bdc", count_norm.to(u.dtype), u)

        deck_left_norm = count_norm.sum(dim=-1, keepdim=True).to(u.dtype)
        is_empty = (~present.any(dim=-1, keepdim=True)).to(u.dtype)

        summary = torch.cat((attn_pool, count_pool, deck_left_norm, is_empty), dim=-1)
        return self.out_proj(summary)


# --------------------------------------------------------------------------- #
# Fused SwiGLU FFN (2-GEMM, Tensor Core & CUDA Graph friendly)
# --------------------------------------------------------------------------- #
class _SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.05):
        super().__init__()
        # Match classical 2-matrix FFN parameter budget: 3 * d_hidden ~= 2 * dim_ff, aligned to 16
        d_hidden = max(16, int(round((dim_feedforward * 2.0 / 3.0) / 16.0)) * 16)
        self.w_gate_val = nn.Linear(d_model, d_hidden * 2)
        self.w_out = nn.Linear(d_hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w_gate_val(x).chunk(2, dim=-1)
        return self.drop(self.w_out(self.drop(F.silu(gate) * val)))


# --------------------------------------------------------------------------- #
# Dual-branch HexHybrid block over 28 tokens
# --------------------------------------------------------------------------- #
class HexHybridFullBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 96,
        d_edge: int = 36,
        nhead: int = 6,
        dim_feedforward: int = 192,
        dropout: float = 0.05,
        use_swiglu: bool = True,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.d_edge = d_edge
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.dropout = dropout
        self.use_qk_norm = use_qk_norm

        self.norm1 = nn.LayerNorm(d_model)

        # Branch A: Local 1-hop directional HexGNN on the 19 board cells
        self.W_dir = nn.Parameter(torch.empty(defs.N_DIRS, d_model, d_edge))
        self.b_dir = nn.Parameter(torch.zeros(defs.N_DIRS, d_edge))
        nn.init.xavier_uniform_(self.W_dir)
        self.W_self = nn.Linear(d_model, d_edge)
        self.W_gate = nn.Linear(d_edge, d_edge)
        self.W_local_out = nn.Linear(d_edge, d_model)

        # Branch B: Global Rel-Biased SDPA on all 28 tokens
        self.qkv = nn.Linear(d_model, d_model * 3)
        if use_qk_norm:
            self.q_norm = nn.RMSNorm(self.d_head)
            self.k_norm = nn.RMSNorm(self.d_head)
        else:
            self.q_norm = None
            self.k_norm = None
        self.rel_bias = nn.Parameter(torch.zeros(N_FULL_SEQ_REL, nhead))
        self.attn_out = nn.Linear(d_model, d_model)
        self.attn_scale = nn.Parameter(torch.full((d_model,), 0.1))

        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        if use_swiglu:
            self.ffn: nn.Module = _SwiGLUFFN(d_model, dim_feedforward, dropout=dropout)
        else:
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
        key_valid: torch.Tensor,
        return_edges: bool = False,
    ):
        bsz, seq_len, _ = seq.shape
        x = self.norm1(seq)

        # Branch A: Local 1-hop directional HexGNN on board slice [1:20]
        x_board = x[:, IDX_BOARD_START:IDX_BOARD_END, :]
        x_nbr = x_board[:, nbr_idx, :]
        msg_nbr = torch.einsum("bndc,dco->bndo", x_nbr, self.W_dir) + self.b_dir
        msg_self = self.W_self(x_board).unsqueeze(2)
        edge_h = F.gelu(msg_self + msg_nbr)
        edge_msg = edge_h * torch.sigmoid(self.W_gate(edge_h)) * valid_mask
        local_out = self.W_local_out(edge_msg.sum(dim=2))

        # Branch B: Global Rel-Biased SDPA across all 28 tokens
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.nhead, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        bias = self.rel_bias[seq_rel].permute(2, 0, 1).unsqueeze(0).to(q.dtype)
        attn_bias = bias.expand(bsz, -1, -1, -1).masked_fill(
            ~key_valid[:, None, None, :], -1e4
        )
        attn_drop = self.dropout if self.training else 0.0
        g_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=attn_drop)
        g_out = g_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        global_out = self.attn_out(g_out) * self.attn_scale

        # Zero-pad-free functional fusion (pure autograd + CUDA Graph friendly)
        combined = torch.cat(
            (
                global_out[:, :IDX_BOARD_START, :],
                global_out[:, IDX_BOARD_START:IDX_BOARD_END, :] + local_out,
                global_out[:, IDX_BOARD_END:, :],
            ),
            dim=1,
        )

        seq = seq + self.drop1(combined)
        seq = seq + self.ffn(self.norm2(seq))
        if return_edges:
            return seq, edge_msg
        return seq


# --------------------------------------------------------------------------- #
# CUDA Graph inference runner for fixed batch buckets
# --------------------------------------------------------------------------- #
class _CUDAGraphBucket:
    __slots__ = ("batch_size", "use_v4", "graph", "in_bufs", "out_pol", "out_wdl", "out_hq")

    def __init__(
        self,
        model: "HexHybridNet",
        batch_size: int,
        device: torch.device,
        amp_dtype: torch.dtype,
    ):
        self.batch_size = batch_size
        self.use_v4 = model.arch_version >= 4
        base_bufs = (
            torch.zeros((batch_size, defs.N_CELLS, encode_full.TILE_FEAT_DIM), dtype=torch.float32, device=device),
            torch.zeros((batch_size, defs.HAND_SIZE, encode_full.TILE_FEAT_DIM), dtype=torch.float32, device=device),
            torch.ones((batch_size, defs.HAND_SIZE), dtype=torch.bool, device=device),
            torch.zeros((batch_size, defs.HAND_SIZE, encode_full.TILE_FEAT_DIM), dtype=torch.float32, device=device),
            torch.ones((batch_size, defs.HAND_SIZE), dtype=torch.bool, device=device),
            torch.zeros((batch_size, 2, encode_full.N_DECK_TYPES, encode_full.DECK_STAT_DIM), dtype=torch.float32, device=device),
            torch.zeros((batch_size, encode_full.GLOBAL_FEAT_DIM), dtype=torch.float32, device=device),
        )
        if self.use_v4:
            self.in_bufs = base_bufs + (
                torch.zeros((batch_size, defs.N_CELLS, encode_full.BOARD_TACTICAL_DIM), dtype=torch.float32, device=device),
                torch.zeros((batch_size, encode_full.GLOBAL_TACTICAL_DIM), dtype=torch.float32, device=device),
            )
        else:
            self.in_bufs = base_bufs

        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(s), torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
            for _ in range(3):
                _ = model(*self.in_bufs)
        torch.cuda.current_stream(device=device).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(*self.in_bufs)
            self.out_pol = out.policy_logits.float()
            self.out_wdl = out.wdl_logits.float()
            self.out_hq = out.hq_hp_pred.float()

    def run(self, encoded: encode_full.EncodedBatch, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        arrays = (
            encoded.board_feats,
            encoded.my_hand_feats,
            encoded.my_hand_mask,
            encoded.opp_hand_feats,
            encoded.opp_hand_mask,
            encoded.deck_stats,
            encoded.global_feats,
        )
        if self.use_v4:
            if encoded.board_tactical is None or encoded.global_tactical is None:
                raise ValueError("v4 CUDA Graph bucket requires encoded.board_tactical and encoded.global_tactical")
            arrays = arrays + (encoded.board_tactical, encoded.global_tactical)
        for buf, arr in zip(self.in_bufs, arrays):
            buf[:n].copy_(torch.from_numpy(arr), non_blocking=True)
        self.graph.replay()
        return self.out_pol[:n], self.out_wdl[:n], self.out_hq[:n]


# --------------------------------------------------------------------------- #
# Named architecture presets (benchmarked on RTX 3060, bf16 + CUDA Graphs)
# --------------------------------------------------------------------------- #
MODEL_PRESETS: dict[str, dict[str, int | float]] = {
    # ~0.69M params | 4 layers | fast prototyping
    "compact": {
        "d_model": 96,
        "d_edge": 36,
        "nhead": 6,
        "num_layers": 4,
        "dim_feedforward": 192,
        "d_policy_pair": 48,
        "dropout": 0.05,
        "value_dropout": 0.25,
        "arch_version": 3,
    },
    # ~1.76M params | 5 layers | 1.00x baseline
    "medium": {
        "d_model": 144,
        "d_edge": 54,
        "nhead": 6,
        "num_layers": 5,
        "dim_feedforward": 288,
        "d_policy_pair": 72,
        "dropout": 0.05,
        "value_dropout": 0.25,
        "arch_version": 3,
    },
    # ~10.61M params | 10 layers | ~1.75x medium; all dims x32 Tensor Core aligned, 2 heads/hex dir
    "large": {
        "d_model": 288,
        "d_edge": 96,
        "nhead": 12,
        "num_layers": 10,
        "dim_feedforward": 576,
        "d_policy_pair": 96,
        "dropout": 0.07,
        "value_dropout": 0.25,
        "arch_version": 3,
    },
}


def get_model_preset(name: str) -> dict[str, int | float]:
    key = name.strip().lower()
    if key not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {name!r}; expected one of {tuple(MODEL_PRESETS)}")
    return dict(MODEL_PRESETS[key])


# --------------------------------------------------------------------------- #
# Full-Game Production Model: HexHybridNet
# --------------------------------------------------------------------------- #
class HexHybridNet(nn.Module):
    """
    Production Policy + WDL Value + Final HQ-HP network for simplified Neuroshima Hex.
    Compact defaults (~600k params): d_model=96, d_edge=36, nhead=6, layers=4.
    """

    def __init__(
        self,
        d_model: int = 96,
        d_edge: int = 36,
        nhead: int = 6,
        num_layers: int = 4,
        dim_feedforward: int = 192,
        d_policy_pair: int = 48,
        dropout: float = 0.05,
        value_dropout: float = 0.25,
        arch_version: int = 3,
        use_cyclic_policy: bool | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_edge = d_edge
        self.nhead = nhead
        self.num_layers = num_layers
        self.d_policy_pair = d_policy_pair
        self.arch_version = int(arch_version)
        # Final locked v4 includes the proven Cyclic 6-Side Policy Head (+40 Elo policy, 99.94% LOS)
        self.use_cyclic_policy = (self.arch_version >= 4) if use_cyclic_policy is None else bool(use_cyclic_policy)
        is_v2 = self.arch_version >= 2
        is_v3 = self.arch_version >= 3
        is_v4 = self.arch_version >= 4
        self._cuda_graphs: dict[int, _CUDAGraphBucket] = {}
        self._cuda_graph_buckets: tuple[int, ...] = ()

        rot_gather = torch.tensor(
            [[(r + s) % defs.N_DIRS for s in range(defs.N_DIRS)] for r in range(defs.N_ROTS)],
            dtype=torch.long,
        )
        self.register_buffer("rot_gather", rot_gather, persistent=False)

        nbr_np = board.NEIGHBORS.astype("int64")
        valid_np = (nbr_np >= 0).astype("float32")
        self.register_buffer("nbr_idx", torch.from_numpy(nbr_np.clip(min=0)), persistent=False)
        self.register_buffer(
            "valid_mask",
            torch.from_numpy(valid_np).view(1, defs.N_CELLS, defs.N_DIRS, 1),
            persistent=False,
        )
        self.register_buffer("seq_rel", _FULL_SEQ_REL.clone(), persistent=False)

        if is_v2:
            # Upgrade 5: 2-layer tile stem with LayerNorm + GELU
            self.tile_embedding: nn.Module = nn.Sequential(
                nn.Linear(encode_full.TILE_FEAT_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.tile_embedding = nn.Linear(encode_full.TILE_FEAT_DIM, d_model)

        self.global_embedding = nn.Sequential(
            nn.Linear(encode_full.GLOBAL_FEAT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        if is_v4:
            # v4 Pillar #4: Empty-hex tactical force-fields + exact fast_battle input planes
            self.board_tactical_embedding: nn.Module | None = nn.Sequential(
                nn.Linear(encode_full.BOARD_TACTICAL_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.global_tactical_embedding: nn.Module | None = nn.Sequential(
                nn.Linear(encode_full.GLOBAL_TACTICAL_DIM, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.board_tactical_embedding = None
            self.global_tactical_embedding = None
        self.deck_encoder = DeckSetEncoder(d_model=d_model, dropout=dropout)

        self.layers = nn.ModuleList(
            [
                HexHybridFullBlock(
                    d_model=d_model,
                    d_edge=d_edge,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    use_swiglu=is_v2,   # Upgrade 3: SwiGLU FFN
                    use_qk_norm=is_v2,  # Upgrade 4: QK-Norm (RMSNorm)
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # --- Policy Head (482 logits: discard, token, end, cell, move, place) ---
        self.discard_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.token_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.end_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.cell_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self.place_hand_proj = nn.Linear(d_model, d_policy_pair)
        self.place_cell_proj = nn.Linear(d_model, d_policy_pair)
        self.place_rot_head = nn.Sequential(
            nn.Linear(d_policy_pair, d_policy_pair),
            nn.GELU(),
            nn.Linear(d_policy_pair, defs.N_ROTS),
        )

        if is_v2:
            # Upgrade 1: Direction-aware place_rot (via GNN edge_msg) + src-conditioned move_head
            self.place_edge_proj = nn.Linear(d_edge, d_policy_pair)
            self.move_src_proj = nn.Linear(d_model, d_policy_pair)
            self.move_cell_proj = nn.Linear(d_model, d_policy_pair)
            self.move_edge_proj = nn.Linear(d_edge, d_policy_pair)
            self.move_rot_head = nn.Sequential(
                nn.Linear(d_policy_pair, d_policy_pair),
                nn.GELU(),
                nn.Linear(d_policy_pair, defs.N_ROTS),
            )
            if self.use_cyclic_policy:
                # Ablation A: 6-Side Cyclic Rotation-Aligned Policy Head
                self.place_hand_sides = nn.Linear(d_model, defs.N_DIRS * d_policy_pair)
                self.place_cell_dirs = nn.Linear(d_model, defs.N_DIRS * d_policy_pair)
                self.move_src_sides = nn.Linear(d_model, defs.N_DIRS * d_policy_pair)
                self.move_cell_dirs = nn.Linear(d_model, defs.N_DIRS * d_policy_pair)
                self.place_dir_head = None
                self.move_dir_head = None
            else:
                self.place_dir_head = nn.Linear(d_policy_pair, 1)
                self.move_dir_head = nn.Linear(d_policy_pair, 1)
                self.place_hand_sides = None
                self.place_cell_dirs = None
                self.move_src_sides = None
                self.move_cell_dirs = None
        else:
            self.move_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, defs.N_ROTS),
            )

        # --- Value (WDL) + Aux Final HQ-HP Heads ---
        self.board_readout = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        if is_v2:
            # Upgrade 2: Slim bottleneck Value Head + Board Attention Pooling + Direct Hand Pools
            self.board_attn_scorer = nn.Linear(d_model, 1)
            d_val = min(d_model, 128)
            self.value_trunk = nn.Sequential(
                nn.Linear(d_model * 7, d_val * 2),
                nn.LayerNorm(d_val * 2),
                nn.GELU(),
                nn.Dropout(value_dropout),
                nn.Linear(d_val * 2, d_val),
                nn.LayerNorm(d_val),
                nn.GELU(),
                nn.Dropout(value_dropout * 0.5),
            )
            self.wdl_head = nn.Linear(d_val, 3)
            self.hq_hp_head = nn.Linear(d_val, 2)
        else:
            self.value_trunk = nn.Sequential(
                nn.Linear(d_model * 5, d_model * 2),
                nn.GELU(),
                nn.Dropout(value_dropout),
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
            )
            self.wdl_head = nn.Linear(d_model, 3)
            self.hq_hp_head = nn.Linear(d_model, 2)

        # --- v3/v4 Training-Only Auxiliary Heads (0.0% inference / CUDA Graph cost) ---
        if is_v3:
            d_val_aux = min(d_model, 128)
            if not is_v4:
                # v3 E1: Battle-Outcome Aux (in v4, exact fast_battle is already an input plane!)
                self.battle_surv_head = nn.Sequential(
                    nn.Linear(d_model, d_model // 2),
                    nn.GELU(),
                    nn.Linear(d_model // 2, 1),
                )
                self.battle_hq_head = nn.Linear(d_val_aux, 2)
            else:
                self.battle_surv_head = None
                self.battle_hq_head = None
            # E4: KataGo Short-Term Value Aux (+8 step lookahead value)
            self.st_val_head = nn.Sequential(
                nn.Dropout(value_dropout),
                nn.Linear(d_val_aux, 1),
            )
            # E5: Opponent Next-Cell Policy Aux (0..18 hex cell, 19 battle/global)
            self.opp_cell_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
            self.opp_global_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
        else:
            self.battle_surv_head = None
            self.battle_hq_head = None
            self.st_val_head = None
            self.opp_cell_head = None
            self.opp_global_head = None

    def enable_cuda_graphs(
        self,
        buckets: tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128, 256),
    ) -> None:
        """
        Capture static CUDA Graphs for common inference batch sizes.
        Safe across in-place `load_state_dict()` weight updates (pointers stay fixed).
        """
        dev = next(self.parameters()).device
        if dev.type != "cuda":
            return
        self.eval()
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._cuda_graphs = {}
        sorted_buckets = tuple(sorted(set(int(b) for b in buckets if b > 0)))
        for b in sorted_buckets:
            self._cuda_graphs[b] = _CUDAGraphBucket(self, b, dev, amp_dtype)
        self._cuda_graph_buckets = sorted_buckets

    def disable_cuda_graphs(self) -> None:
        self._cuda_graphs = {}
        self._cuda_graph_buckets = ()

    def _forward_core(
        self,
        board_feats: torch.Tensor,
        my_hand_feats: torch.Tensor,
        my_hand_mask: torch.Tensor,
        opp_hand_feats: torch.Tensor,
        opp_hand_mask: torch.Tensor,
        deck_stats: torch.Tensor,
        global_feats: torch.Tensor,
        board_tactical: torch.Tensor | None = None,
        global_tactical: torch.Tensor | None = None,
        compute_aux: bool = False,
    ) -> HexHybridTrainOutput:
        bsz = board_feats.shape[0]
        device = board_feats.device

        g_emb = self.global_embedding(global_feats)
        if self.global_tactical_embedding is not None:
            if global_tactical is None:
                raise ValueError("HexHybridNet arch_version >= 4 requires global_tactical tensor")
            g_emb = g_emb + self.global_tactical_embedding(global_tactical)
        g_tok = g_emb.unsqueeze(1)

        b_tok = self.tile_embedding(board_feats)
        if self.board_tactical_embedding is not None:
            if board_tactical is None:
                raise ValueError("HexHybridNet arch_version >= 4 requires board_tactical tensor")
            b_tok = b_tok + self.board_tactical_embedding(board_tactical)

        mh_tok = self.tile_embedding(my_hand_feats) * my_hand_mask.unsqueeze(-1).to(b_tok.dtype)
        oh_tok = self.tile_embedding(opp_hand_feats) * opp_hand_mask.unsqueeze(-1).to(b_tok.dtype)
        d_tok = self.deck_encoder(deck_stats, self.tile_embedding)

        seq = torch.cat((g_tok, b_tok, mh_tok, oh_tok, d_tok), dim=1)

        ones_left = torch.ones((bsz, 1 + defs.N_CELLS), dtype=torch.bool, device=device)
        ones_right = torch.ones((bsz, 2), dtype=torch.bool, device=device)
        key_valid = torch.cat((ones_left, my_hand_mask, opp_hand_mask, ones_right), dim=1)

        last_edge_msg = None
        last_idx = self.num_layers - 1
        for i, layer in enumerate(self.layers):
            if self.arch_version >= 2 and i == last_idx:
                seq, last_edge_msg = layer(
                    seq, self.nbr_idx, self.valid_mask, self.seq_rel, key_valid, return_edges=True
                )
            else:
                seq = layer(seq, self.nbr_idx, self.valid_mask, self.seq_rel, key_valid)

        out = self.final_norm(seq)

        h_global = out[:, IDX_GLOBAL, :]
        h_cells = out[:, IDX_BOARD_START:IDX_BOARD_END, :]
        h_my_hand = out[:, IDX_MY_HAND_START:IDX_MY_HAND_END, :]
        h_opp_hand = out[:, IDX_OPP_HAND_START:IDX_OPP_HAND_END, :]
        h_my_deck = out[:, IDX_MY_DECK, :]
        h_opp_deck = out[:, IDX_OPP_DECK, :]

        discard_logits = self.discard_head(h_my_hand).squeeze(-1)
        token_logits = self.token_head(h_my_hand).squeeze(-1)
        end_logit = self.end_head(h_global)
        cell_logits = self.cell_head(h_cells).squeeze(-1)

        ph = self.place_hand_proj(h_my_hand)
        pc = self.place_cell_proj(h_cells)
        pair = F.gelu(ph.unsqueeze(2) + pc.unsqueeze(1) + ph.unsqueeze(2) * pc.unsqueeze(1))

        if self.arch_version >= 2:
            src_mask = board_feats[:, :, encode_full.TF_IS_SELECTED].unsqueeze(-1).to(h_cells.dtype)
            h_src = (h_cells * src_mask).sum(dim=1, keepdim=True)
            ms = self.move_src_proj(h_src)
            mc = self.move_cell_proj(h_cells)
            mpair = F.gelu(ms + mc + ms * mc)

            if self.use_cyclic_policy:
                scale = self.d_policy_pair ** -0.5
                ph_sides = self.place_hand_sides(h_my_hand).view(bsz, defs.HAND_SIZE, defs.N_DIRS, self.d_policy_pair)
                pe_dirs = F.gelu(
                    self.place_edge_proj(last_edge_msg)
                    + self.place_cell_dirs(h_cells).view(bsz, defs.N_CELLS, defs.N_DIRS, self.d_policy_pair)
                )
                pe_rot = pe_dirs[:, :, self.rot_gather, :]  # [B, 19, 6(r), 6(s), d_pair]
                place_cyc = torch.einsum("bhsd,bcrsd->bhcr", ph_sides, pe_rot) * scale
                place_logits = (self.place_rot_head(pair) + place_cyc).reshape(bsz, -1)

                ms_sides = self.move_src_sides(h_src).view(bsz, defs.N_DIRS, self.d_policy_pair)
                me_dirs = F.gelu(
                    self.move_edge_proj(last_edge_msg)
                    + self.move_cell_dirs(h_cells).view(bsz, defs.N_CELLS, defs.N_DIRS, self.d_policy_pair)
                )
                me_rot = me_dirs[:, :, self.rot_gather, :]  # [B, 19, 6(r), 6(s), d_pair]
                move_cyc = torch.einsum("bsd,bcrsd->bcr", ms_sides, me_rot) * scale
                move_logits = (self.move_rot_head(mpair) + move_cyc).reshape(bsz, -1)
            else:
                pe = self.place_edge_proj(last_edge_msg)
                pdir = F.gelu(pair.unsqueeze(3) + pe.unsqueeze(1) + pair.unsqueeze(3) * pe.unsqueeze(1))
                place_logits = (self.place_rot_head(pair) + self.place_dir_head(pdir).squeeze(-1)).reshape(bsz, -1)

                me = self.move_edge_proj(last_edge_msg)
                mdir = F.gelu(mpair.unsqueeze(2) + me + mpair.unsqueeze(2) * me)
                move_logits = (self.move_rot_head(mpair) + self.move_dir_head(mdir).squeeze(-1)).reshape(bsz, -1)
        else:
            move_logits = self.move_head(h_cells).reshape(bsz, -1)
            place_logits = self.place_rot_head(pair).reshape(bsz, -1)

        policy_logits = torch.cat(
            (discard_logits, token_logits, end_logit, cell_logits, move_logits, place_logits),
            dim=-1,
        )

        br = self.board_readout(h_cells)
        br_mean = br.mean(dim=1)
        if self.arch_version >= 2:
            b_scores = self.board_attn_scorer(br).squeeze(-1).float()
            b_weights = F.softmax(b_scores, dim=-1).to(br.dtype)
            br_attn = torch.einsum("bn,bnc->bc", b_weights, br)

            mh_w = my_hand_mask.unsqueeze(-1).to(h_cells.dtype)
            oh_w = opp_hand_mask.unsqueeze(-1).to(h_cells.dtype)
            h_mh_pool = (h_my_hand * mh_w).sum(dim=1) / mh_w.sum(dim=1).clamp(min=1.0)
            h_oh_pool = (h_opp_hand * oh_w).sum(dim=1) / oh_w.sum(dim=1).clamp(min=1.0)

            v_feat = self.value_trunk(
                torch.cat((h_global, br_attn, br_mean, h_mh_pool, h_oh_pool, h_my_deck, h_opp_deck), dim=-1)
            )
        else:
            br_max = br.max(dim=1).values
            v_feat = self.value_trunk(
                torch.cat((h_global, br_mean, br_max, h_my_deck, h_opp_deck), dim=-1)
            )
        wdl_logits = self.wdl_head(v_feat)
        hq_hp_pred = self.hq_hp_head(v_feat)

        b_surv = b_hq = st_v = opp_c = None
        if compute_aux and self.arch_version >= 3:
            if self.battle_surv_head is not None:
                b_surv = self.battle_surv_head(h_cells).squeeze(-1)
            if self.battle_hq_head is not None:
                b_hq = self.battle_hq_head(v_feat)
            if self.st_val_head is not None:
                st_v = torch.tanh(self.st_val_head(v_feat).squeeze(-1))
            if self.opp_cell_head is not None and self.opp_global_head is not None:
                opp_c = torch.cat(
                    (self.opp_cell_head(h_cells).squeeze(-1), self.opp_global_head(h_global)),
                    dim=-1,
                )

        return HexHybridTrainOutput(
            policy_logits=policy_logits,
            wdl_logits=wdl_logits,
            hq_hp_pred=hq_hp_pred,
            battle_surv_logits=b_surv,
            battle_hq_pred=b_hq,
            st_val_pred=st_v,
            opp_cell_logits=opp_c,
        )

    def forward(
        self,
        board_feats: torch.Tensor,
        my_hand_feats: torch.Tensor,
        my_hand_mask: torch.Tensor,
        opp_hand_feats: torch.Tensor,
        opp_hand_mask: torch.Tensor,
        deck_stats: torch.Tensor,
        global_feats: torch.Tensor,
        board_tactical: torch.Tensor | None = None,
        global_tactical: torch.Tensor | None = None,
    ) -> HexHybridOutput:
        # Pure inference / CUDA Graph path: skips v3/v4 aux heads completely (0.0% overhead!)
        out = self._forward_core(
            board_feats, my_hand_feats, my_hand_mask,
            opp_hand_feats, opp_hand_mask, deck_stats, global_feats,
            board_tactical=board_tactical,
            global_tactical=global_tactical,
            compute_aux=False,
        )
        return HexHybridOutput(
            policy_logits=out.policy_logits,
            wdl_logits=out.wdl_logits,
            hq_hp_pred=out.hq_hp_pred,
        )

    def forward_train_encoded(self, batch: encode_full.EncodedBatch, device: torch.device) -> HexHybridTrainOutput:
        bt = (
            torch.from_numpy(batch.board_tactical).to(device, non_blocking=True)
            if (self.arch_version >= 4 and batch.board_tactical is not None)
            else None
        )
        gt = (
            torch.from_numpy(batch.global_tactical).to(device, non_blocking=True)
            if (self.arch_version >= 4 and batch.global_tactical is not None)
            else None
        )
        return self._forward_core(
            board_feats=torch.from_numpy(batch.board_feats).to(device, non_blocking=True),
            my_hand_feats=torch.from_numpy(batch.my_hand_feats).to(device, non_blocking=True),
            my_hand_mask=torch.from_numpy(batch.my_hand_mask).to(device, non_blocking=True),
            opp_hand_feats=torch.from_numpy(batch.opp_hand_feats).to(device, non_blocking=True),
            opp_hand_mask=torch.from_numpy(batch.opp_hand_mask).to(device, non_blocking=True),
            deck_stats=torch.from_numpy(batch.deck_stats).to(device, non_blocking=True),
            global_feats=torch.from_numpy(batch.global_feats).to(device, non_blocking=True),
            board_tactical=bt,
            global_tactical=gt,
            compute_aux=(self.arch_version >= 3),
        )

    def forward_encoded(self, batch: encode_full.EncodedBatch, device: torch.device) -> HexHybridOutput:
        bt = (
            torch.from_numpy(batch.board_tactical).to(device, non_blocking=True)
            if (self.arch_version >= 4 and batch.board_tactical is not None)
            else None
        )
        gt = (
            torch.from_numpy(batch.global_tactical).to(device, non_blocking=True)
            if (self.arch_version >= 4 and batch.global_tactical is not None)
            else None
        )
        return self(
            board_feats=torch.from_numpy(batch.board_feats).to(device, non_blocking=True),
            my_hand_feats=torch.from_numpy(batch.my_hand_feats).to(device, non_blocking=True),
            my_hand_mask=torch.from_numpy(batch.my_hand_mask).to(device, non_blocking=True),
            opp_hand_feats=torch.from_numpy(batch.opp_hand_feats).to(device, non_blocking=True),
            opp_hand_mask=torch.from_numpy(batch.opp_hand_mask).to(device, non_blocking=True),
            deck_stats=torch.from_numpy(batch.deck_stats).to(device, non_blocking=True),
            global_feats=torch.from_numpy(batch.global_feats).to(device, non_blocking=True),
            board_tactical=bt,
            global_tactical=gt,
        )

    @staticmethod
    def _mcts_value_from_tensors(
        wdl_logits: torch.Tensor,
        hq_hp_pred: torch.Tensor,
        score_weight: float = 0.05,
    ) -> torch.Tensor:
        wdl = F.softmax(wdl_logits.float(), dim=-1)
        v = wdl[:, 0] - wdl[:, 2]
        if score_weight > 0.0:
            hp_diff = (hq_hp_pred[:, 0] - hq_hp_pred[:, 1]).float().clamp(-1.0, 1.0)
            v = v + score_weight * hp_diff
        return v

    @staticmethod
    def mcts_value(output: HexHybridOutput, score_weight: float = 0.05) -> torch.Tensor:
        return HexHybridNet._mcts_value_from_tensors(
            output.wdl_logits, output.hq_hp_pred, score_weight=score_weight
        )

    def _run_eval_encoded(
        self,
        encoded: encode_full.EncodedBatch,
        device: torch.device,
        use_amp: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = encoded.board_feats.shape[0]
        if (
            use_amp
            and device.type == "cuda"
            and not self.training
            and self._cuda_graph_buckets
        ):
            for b in self._cuda_graph_buckets:
                if n <= b:
                    return self._cuda_graphs[b].run(encoded, n)

        amp_enabled = use_amp and device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if (amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = self.forward_encoded(encoded, device)
        return out.policy_logits.float(), out.wdl_logits.float(), out.hq_hp_pred.float()

    @torch.inference_mode()
    def infer_mcts(
        self,
        states_np: np.ndarray,
        device: torch.device | None = None,
        use_amp: bool = True,
        score_weight: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fast MCTS inference path (uses CUDA Graphs when enabled; single D2H sync).
        Returns `(policy_logits[N, 482], mcts_values[N])`.
        """
        self.eval()
        dev = device or next(self.parameters()).device
        encoded = encode_full.encode_states(states_np, include_v4=(self.arch_version >= 4))
        pol_t, wdl_t, hq_t = self._run_eval_encoded(encoded, dev, use_amp=use_amp)
        val_t = self._mcts_value_from_tensors(wdl_t, hq_t, score_weight=score_weight)
        # Pack into one contiguous tensor for a single D2H sync!
        packed = torch.cat((pol_t, val_t.unsqueeze(1)), dim=1).cpu().numpy()
        return packed[:, :encode_full.POLICY_SIZE], packed[:, encode_full.POLICY_SIZE]

    @torch.inference_mode()
    def infer_states(
        self,
        states_np: np.ndarray,
        device: torch.device | None = None,
        use_amp: bool = True,
        score_weight: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Full inspection inference: `(policy_logits, mcts_values, wdl_probs, hq_hp)`."""
        self.eval()
        dev = device or next(self.parameters()).device
        encoded = encode_full.encode_states(states_np, include_v4=(self.arch_version >= 4))
        pol_t, wdl_t, hq_t = self._run_eval_encoded(encoded, dev, use_amp=use_amp)
        wdl_p = F.softmax(wdl_t, dim=-1)
        val_t = self._mcts_value_from_tensors(wdl_t, hq_t, score_weight=score_weight)
        packed = torch.cat((pol_t, val_t.unsqueeze(1), wdl_p, hq_t), dim=1).cpu().numpy()
        p_end = encode_full.POLICY_SIZE
        return (
            packed[:, :p_end],
            packed[:, p_end],
            packed[:, p_end + 1: p_end + 4],
            packed[:, p_end + 4: p_end + 6],
        )


# --------------------------------------------------------------------------- #
# Multi-task Gumbel AlphaZero / KataGo loss (supports Playout Cap Randomization)
# --------------------------------------------------------------------------- #
def compute_az_loss(
    output: HexHybridOutput | HexHybridTrainOutput,
    target_policy: torch.Tensor,                # float32[B, 482]
    target_wdl: torch.Tensor,                   # int64[B] or float32[B, 3]
    target_hq_hp: torch.Tensor,                 # float32[B, 2]
    legal_mask: torch.Tensor | None = None,     # bool[B, 482]
    policy_mask: torch.Tensor | None = None,    # float32[B] (1.0=train policy, 0.0=value-only fast cap)
    value_weight: float = 1.0,
    hq_weight: float = 0.5,
    wdl_label_smoothing: float = 0.0,
    # Optional v3 training-only auxiliary targets & weights
    battle_occ: torch.Tensor | None = None,     # float32[B, 19]
    battle_surv: torch.Tensor | None = None,    # float32[B, 19]
    battle_hq_dmg: torch.Tensor | None = None,  # float32[B, 2]
    short_term_v: torch.Tensor | None = None,   # float32[B]
    opp_next_act: torch.Tensor | None = None,   # int64[B] (0..19, -1 invalid)
    opp_next_valid: torch.Tensor | None = None, # float32[B]
    battle_aux_weight: float = 0.10,
    st_val_weight: float = 0.20,
    opp_aux_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = output.policy_logits.float()
    if legal_mask is not None:
        logits = logits.masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(logits, dim=-1)
    if legal_mask is not None:
        per_sample_pol = -(target_policy.float() * log_probs.masked_fill(~legal_mask, 0.0)).sum(dim=-1)
    else:
        per_sample_pol = -(target_policy.float() * log_probs).sum(dim=-1)

    if policy_mask is not None:
        pm = policy_mask.float()
        denom = pm.sum().clamp(min=1.0)
        policy_loss = (per_sample_pol * pm).sum() / denom
    else:
        policy_loss = per_sample_pol.mean()

    wdl_logits = output.wdl_logits.float()
    if target_wdl.ndim == 1:
        wdl_loss = F.cross_entropy(wdl_logits, target_wdl.long(), label_smoothing=float(wdl_label_smoothing))
    else:
        wdl_log_p = F.log_softmax(wdl_logits, dim=-1)
        wdl_loss = -(target_wdl.float() * wdl_log_p).sum(dim=-1).mean()

    hq_loss = F.smooth_l1_loss(output.hq_hp_pred.float(), target_hq_hp.float(), beta=0.1)
    total = policy_loss + value_weight * wdl_loss + hq_weight * hq_loss

    aux_b_val = 0.0
    aux_st_val = 0.0
    aux_opp_val = 0.0
    if isinstance(output, HexHybridTrainOutput):
        if (
            battle_aux_weight > 0.0
            and output.battle_surv_logits is not None
            and battle_occ is not None
            and battle_surv is not None
        ):
            bce_per = F.binary_cross_entropy_with_logits(
                output.battle_surv_logits.float(), battle_surv.float(), reduction="none"
            )
            occ_f = battle_occ.float()
            loss_surv = (bce_per * occ_f).sum() / occ_f.sum().clamp(min=1.0)
            loss_b = loss_surv
            if output.battle_hq_pred is not None and battle_hq_dmg is not None:
                loss_b = loss_b + F.smooth_l1_loss(output.battle_hq_pred.float(), battle_hq_dmg.float(), beta=0.1)
            total = total + battle_aux_weight * loss_b
            aux_b_val = float(loss_b.detach().item())

        if (
            st_val_weight > 0.0
            and output.st_val_pred is not None
            and short_term_v is not None
        ):
            loss_st = F.smooth_l1_loss(output.st_val_pred.float(), short_term_v.float(), beta=0.2)
            total = total + st_val_weight * loss_st
            aux_st_val = float(loss_st.detach().item())

        if (
            opp_aux_weight > 0.0
            and output.opp_cell_logits is not None
            and opp_next_act is not None
            and opp_next_valid is not None
        ):
            ov = opp_next_valid.float()
            if float(ov.sum().item()) > 0.0:
                ce_opp = F.cross_entropy(
                    output.opp_cell_logits.float(), opp_next_act.long().clamp(min=0), reduction="none"
                )
                loss_opp = (ce_opp * ov).sum() / ov.sum().clamp(min=1.0)
                total = total + opp_aux_weight * loss_opp
                aux_opp_val = float(loss_opp.detach().item())

    metrics = {
        "loss": float(total.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "wdl_loss": float(wdl_loss.detach().item()),
        "hq_loss": float(hq_loss.detach().item()),
        "aux_battle_loss": aux_b_val,
        "aux_st_loss": aux_st_val,
        "aux_opp_loss": aux_opp_val,
    }
    return total, metrics
