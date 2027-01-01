"""
nhex.bots.neural_bot: Arena-ready Bot wrappers for HexHybridNet checkpoints:
  * PolicyBot           : 0-search policy argmax / temperature sampling (~0.5 ms)
  * Value1PlyBot        : evaluates all legal 1-ply children in one GPU batch
  * GumbelMCTSBot       : Gumbel AlphaZero MCTS (supports PIMC multi-determinization)
  * EndgameSolverWrapper: wraps any Bot with exact Numba alpha-beta in PHASE_FINAL
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .. import defs
from ..encode import full as encode_full
from ..engine import rules
from ..mcts.endgame_solver import solve_endgame_jit
from ..mcts.gumbel import GumbelConfig, _terminal_value, gumbel_search_batch
from ..models.compat import infer_arch_flags, infer_arch_version, inspect_checkpoint
from ..models.hex_hybrid_net import HexHybridNet
from .base import Bot
from .heuristic_bot import _randomize_both_undrawn


def load_hex_hybrid_checkpoint(
    path: str | Path,
    device: torch.device | None = None,
    verify: bool = True,
) -> tuple[HexHybridNet, dict]:
    if verify:
        report = inspect_checkpoint(path)
        if not report.compatible:
            raise ValueError(f"Incompatible checkpoint '{path}': {'; '.join(report.errors)}")
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    cfg = ckpt.get("model_config", {})
    sd = ckpt["model_state_dict"]
    inferred_arch = infer_arch_version(sd)
    arch_ver = int(cfg.get("arch_version", inferred_arch))
    flags = infer_arch_flags(sd, arch_ver)
    model = HexHybridNet(
        d_model=cfg.get("d_model", 96),
        d_edge=cfg.get("d_edge", 36),
        nhead=cfg.get("nhead", 6),
        num_layers=cfg.get("num_layers", 4),
        dim_feedforward=cfg.get("dim_feedforward", 192),
        d_policy_pair=cfg.get("d_policy_pair", 48),
        dropout=cfg.get("dropout", 0.05),
        value_dropout=cfg.get("value_dropout", 0.25 if arch_ver >= 2 else 0.10),
        arch_version=arch_ver,
        use_cyclic_policy=bool(cfg.get("use_cyclic_policy", flags["use_cyclic_policy"])),
    ).to(dev)
    model.load_state_dict(sd)
    model.eval()
    return model, ckpt


class PolicyBot(Bot):
    """0-search neural bot choosing directly from `policy_logits`."""

    def __init__(
        self,
        model: HexHybridNet,
        device: torch.device | None = None,
        temperature: float = 0.0,
        name: str = "PolicyBot",
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.temperature = float(temperature)
        self.name = name
        self._actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)

    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = int(rules.legal_actions(state, self._actions))
        if n <= 0:
            raise ValueError("PolicyBot called on terminal state")
        if n == 1:
            return self._actions[0].copy()

        policy_logits, _ = self.model.infer_mcts(state[None, :], device=self.device)
        idxs = np.array(
            [encode_full.action_to_policy_idx(self._actions[k]) for k in range(n)],
            dtype=np.int32,
        )
        logits = policy_logits[0, idxs].astype(np.float64)

        if self.temperature <= 1e-6:
            chosen = int(np.argmax(logits))
        else:
            scaled = (logits - float(np.max(logits))) / self.temperature
            probs = np.exp(scaled)
            probs /= float(np.sum(probs))
            chosen = int(rng.choice(n, p=probs))
        return self._actions[chosen].copy()

    def select_actions_batch(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        bsz = states.shape[0]
        policy_logits, _ = self.model.infer_mcts(states, device=self.device)
        out = np.empty((bsz, defs.ACTION_LEN), dtype=np.int8)
        for i in range(bsz):
            n = int(rules.legal_actions(states[i], self._actions))
            if n == 1:
                out[i] = self._actions[0]
                continue
            idxs = np.array(
                [encode_full.action_to_policy_idx(self._actions[k]) for k in range(n)],
                dtype=np.int32,
            )
            logits = policy_logits[i, idxs].astype(np.float64)
            if self.temperature <= 1e-6:
                chosen = int(np.argmax(logits))
            else:
                scaled = (logits - float(np.max(logits))) / self.temperature
                probs = np.exp(scaled)
                probs /= float(np.sum(probs))
                chosen = int(rng.choice(n, p=probs))
            out[i] = self._actions[chosen]
        return out


class Value1PlyBot(Bot):
    """
    1-ply value-only neural bot: applies every legal action and evaluates all
    resulting child states in a single batched GPU forward pass.
    """

    def __init__(
        self,
        model: HexHybridNet,
        device: torch.device | None = None,
        score_weight: float = 0.05,
        name: str = "Value1PlyBot",
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.score_weight = float(score_weight)
        self.name = name
        self._actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
        self._alive = np.empty(defs.N_CELLS, dtype=np.int8)
        self._prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
        self._dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = int(rules.legal_actions(state, self._actions))
        if n <= 0:
            raise ValueError("Value1PlyBot called on terminal state")
        if n == 1:
            return self._actions[0].copy()

        # Shuffle undrawn piles on a local copy so turn-ending lookahead never peeks at real draws
        root = state.copy()
        _randomize_both_undrawn(root, int(rng.integers(1, 2**31 - 1)))

        me = int(root[defs.META_PLAYER])
        children = np.empty((n, defs.STATE_LEN), dtype=np.int8)
        scores = np.empty(n, dtype=np.float64)
        non_term_indices: list[int] = []

        for i in range(n):
            rules.apply_action(
                root, self._actions[i], children[i], self._alive, self._prebattle, self._dummy_log
            )
            if children[i, defs.META_DONE] != 0:
                scores[i] = _terminal_value(children[i], me, self.score_weight)
            else:
                non_term_indices.append(i)

        if non_term_indices:
            sub = children[non_term_indices]
            _, vals = self.model.infer_mcts(
                sub, device=self.device, score_weight=self.score_weight
            )
            for j, orig_i in enumerate(non_term_indices):
                child_player = int(children[orig_i, defs.META_PLAYER])
                v = float(vals[j])
                scores[orig_i] = v if child_player == me else -v

        best = int(np.argmax(scores))
        return self._actions[best].copy()


class GumbelMCTSBot(Bot):
    """
    Gumbel AlphaZero MCTS bot.
    When `num_determinizations > 1`, runs PIMC (batched across all determinizations
    in parallel on GPU!) and picks the action with the highest averaged improved policy.
    """

    def __init__(
        self,
        model: HexHybridNet,
        device: torch.device | None = None,
        num_simulations: int = 32,
        max_considered_actions: int = 16,
        num_determinizations: int = 1,
        add_gumbel_noise: bool = False,
        score_weight: float = 0.05,
        use_chance_nodes: bool = False,
        pw_c: float = 1.2,
        pw_alpha: float = 0.55,
        use_crn: bool = True,
        name: str | None = None,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.num_determinizations = max(1, int(num_determinizations))
        self.cfg = GumbelConfig(
            num_simulations=num_simulations,
            max_considered_actions=max_considered_actions,
            score_weight=score_weight,
            add_gumbel_noise=add_gumbel_noise,
            randomize_undrawn=True,
            use_chance_nodes=use_chance_nodes,
            pw_c=pw_c,
            pw_alpha=pw_alpha,
            use_crn=use_crn,
        )
        tag = "ExpectiMCTS" if use_chance_nodes else "GumbelMCTS"
        self.name = name or f"{tag}({num_simulations}s)"
        self._actions = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)

    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = int(rules.legal_actions(state, self._actions))
        if n <= 0:
            raise ValueError("GumbelMCTSBot called on terminal state")
        if n == 1:
            return self._actions[0].copy()

        if self.num_determinizations == 1:
            chosen, _, _ = gumbel_search_batch(
                state[None, :], self.model, self.device, rng, cfg=self.cfg
            )
            return chosen[0].copy()

        # PIMC: batch `D` determinized trees in parallel on GPU and average improved policy
        batch = np.repeat(state[None, :], self.num_determinizations, axis=0)
        _, improved_pi, _ = gumbel_search_batch(batch, self.model, self.device, rng, cfg=self.cfg)
        avg_pi = improved_pi.mean(axis=0)

        best_k = 0
        best_p = -1.0
        for k in range(n):
            p = float(avg_pi[encode_full.action_to_policy_idx(self._actions[k])])
            if p > best_p:
                best_p = p
                best_k = k
        return self._actions[best_k].copy()

    def select_actions_batch(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        bsz = states.shape[0]
        if self.num_determinizations == 1:
            chosen, _, _ = gumbel_search_batch(states, self.model, self.device, rng, cfg=self.cfg)
            return chosen

        # PIMC batched over all B * D trees simultaneously!
        rep = np.repeat(states, self.num_determinizations, axis=0)
        _, improved_pi, _ = gumbel_search_batch(rep, self.model, self.device, rng, cfg=self.cfg)
        avg_pi = improved_pi.reshape(bsz, self.num_determinizations, -1).mean(axis=1)
        out = np.empty((bsz, defs.ACTION_LEN), dtype=np.int8)
        for i in range(bsz):
            n = int(rules.legal_actions(states[i], self._actions))
            best_k = 0
            best_p = -1.0
            for k in range(n):
                p = float(avg_pi[i, encode_full.action_to_policy_idx(self._actions[k])])
                if p > best_p:
                    best_p = p
                    best_k = k
            out[i] = self._actions[best_k]
        return out


class EndgameSolverWrapper(Bot):
    """
    Wraps any `Bot` with the exact Numba alpha-beta Endgame Solver for
    deterministic `PHASE_FINAL` positions (falls back cleanly on node budget).
    """

    def __init__(self, inner: Bot, max_nodes: int = 50_000, name: str | None = None):
        self.inner = inner
        self.max_nodes = int(max_nodes)
        self.name = name or f"{inner.name}+Solver"
        self._out = np.empty(defs.ACTION_LEN, dtype=np.int8)

    def reset(self) -> None:
        self.inner.reset()

    def select_action(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        solved, _, _ = solve_endgame_jit(state, self.max_nodes, self._out)
        if solved:
            return self._out.copy()
        return self.inner.select_action(state, rng)

    def select_actions_batch(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        bsz = states.shape[0]
        out = np.empty((bsz, defs.ACTION_LEN), dtype=np.int8)
        fallback_idx: list[int] = []
        for i in range(bsz):
            solved, _, _ = solve_endgame_jit(states[i], self.max_nodes, self._out)
            if solved:
                out[i] = self._out
            else:
                fallback_idx.append(i)
        if fallback_idx:
            sub = states[fallback_idx]
            sub_acts = self.inner.select_actions_batch(sub, rng)
            for j, orig_i in enumerate(fallback_idx):
                out[orig_i] = sub_acts[j]
        return out
