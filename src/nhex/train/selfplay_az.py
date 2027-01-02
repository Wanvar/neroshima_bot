"""
nhex.train.selfplay_az: Optimized Gumbel AlphaZero self-play & training loop
for Compact HexHybridNet (~600k params).

Optimizations included
----------------------
* CUDA Graphs on `best_model` for ultra-low-latency GPU inference.
* Adaptive phase-batched Gumbel MCTS (saturates GPU across parallel games AND
  tail games).
* KataGo-style Playout Cap Randomization: `full_search_prob` (25%) moves use
  full budget (`num_simulations=32`) and train Policy + Value; remaining 75%
  use fast budget (`fast_simulations=8`) and train Value (`WDL` + `HQ HP`) only.
* Exact C6 rotational augmentation (6x data for free) on-the-fly during training.
* Batched Arena (`play_match_batched`) for 15-20x faster evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .. import defs
from ..bots.arena import play_match_batched
from ..bots.heuristic_bot import HeuristicBot, SearchBot
from ..bots.neural_bot import (
    EndgameSolverWrapper,
    GumbelMCTSBot,
    load_hex_hybrid_checkpoint,
)
from ..encode import full as encode_full
from ..engine import rules, state as est
from ..mcts.gumbel import GumbelConfig, gumbel_search_batch
from ..models.compat import engine_metadata, inspect_checkpoint
from ..models.hex_hybrid_net import HexHybridNet, MODEL_PRESETS, compute_az_loss, get_model_preset
from .async_eval import AsyncEvaluatorClient
from .aux_targets import (
    augment_batch_c6_with_aux,
    compute_battle_aux_batch,
    compute_game_st_and_opp,
    compute_game_td_returns,
)
from .shards import katago_window_size, load_shards_concat, save_shard

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ReplayBuffer:
    """
    FIFO ring-buffer with KataGo-style sublinear growing training window W(N)
    and optional gentle recency weighting.
    """

    def __init__(
        self,
        capacity: int = 500_000,
        min_window: int = 120_000,
        window_alpha: float = 0.75,
    ):
        self.capacity = int(capacity)
        self.min_window = int(min_window)
        self.window_alpha = float(window_alpha)
        self.states = np.empty((capacity, defs.STATE_LEN), dtype=np.int8)
        self.policies = np.empty((capacity, encode_full.POLICY_SIZE), dtype=np.float32)
        self.wdl = np.empty(capacity, dtype=np.int8)
        self.hq_hp = np.empty((capacity, 2), dtype=np.float32)
        self.legal_masks = np.empty((capacity, encode_full.POLICY_SIZE), dtype=np.bool_)
        self.policy_mask = np.empty(capacity, dtype=np.float32)
        # v3 training-only auxiliary targets (0.0% inference cost)
        self.battle_occ = np.zeros((capacity, defs.N_CELLS), dtype=np.uint8)
        self.battle_surv = np.zeros((capacity, defs.N_CELLS), dtype=np.uint8)
        self.battle_hq_dmg = np.zeros((capacity, 2), dtype=np.float32)
        self.short_term_v = np.zeros(capacity, dtype=np.float32)
        self.td_returns = np.zeros(capacity, dtype=np.float32)
        self.opp_next_act = np.full(capacity, -1, dtype=np.int16)
        self.opp_next_valid = np.zeros(capacity, dtype=np.uint8)
        self.size = 0
        self.cursor = 0
        self.total_added = 0

    def active_window_size(self) -> int:
        if self.size == 0:
            return 0
        if self.window_alpha <= 0.0:
            return self.size
        target_w = katago_window_size(
            self.total_added,
            min_window=self.min_window,
            max_window=self.capacity,
            alpha=self.window_alpha,
        )
        return min(self.size, target_w)

    def add_game(
        self,
        game_states: list[np.ndarray],
        game_policies: list[np.ndarray],
        game_players: list[int],
        game_pol_mask: list[float],
        winner: int,
        hp1_norm: float,
        hp2_norm: float,
        game_root_vals: list[float] | None = None,
        game_action_idxs: list[int] | None = None,
        zero_opp_next: bool = False,
        td_lambda: float = 0.92,
    ) -> int:
        n = len(game_states)
        if n == 0:
            return 0

        states_arr = np.stack(game_states, axis=0)
        masks_arr = encode_full.legal_policy_masks_batch(states_arr)
        occ_arr, surv_arr, bhq_arr = compute_battle_aux_batch(states_arr)
        if game_root_vals is not None and game_action_idxs is not None:
            st_v_arr, opp_act_arr, opp_val_arr = compute_game_st_and_opp(
                game_states, game_players, game_root_vals, game_action_idxs, winner, horizon=8
            )
            td_ret_arr = compute_game_td_returns(
                game_players, game_root_vals, winner, td_lambda=td_lambda
            )
            if zero_opp_next:
                opp_val_arr[:] = 0
        else:
            st_v_arr = np.zeros(n, dtype=np.float32)
            td_ret_arr = np.array(
                [0.0 if winner == defs.WINNER_DRAW else (1.0 if winner == p else -1.0) for p in game_players],
                dtype=np.float32,
            )
            opp_act_arr = np.full(n, -1, dtype=np.int16)
            opp_val_arr = np.zeros(n, dtype=np.uint8)

        for i in range(n):
            p = game_players[i]
            if winner == defs.WINNER_DRAW:
                w_cls = 1
            elif winner == p:
                w_cls = 0
            else:
                w_cls = 2

            idx = self.cursor
            self.states[idx] = states_arr[i]
            self.policies[idx] = game_policies[i]
            self.wdl[idx] = w_cls
            if p == defs.OWNER_P1:
                self.hq_hp[idx, 0] = hp1_norm
                self.hq_hp[idx, 1] = hp2_norm
            else:
                self.hq_hp[idx, 0] = hp2_norm
                self.hq_hp[idx, 1] = hp1_norm
            self.legal_masks[idx] = masks_arr[i]
            self.policy_mask[idx] = game_pol_mask[i]
            self.battle_occ[idx] = occ_arr[i]
            self.battle_surv[idx] = surv_arr[i]
            self.battle_hq_dmg[idx] = bhq_arr[i]
            self.short_term_v[idx] = st_v_arr[i]
            self.td_returns[idx] = td_ret_arr[i]
            self.opp_next_act[idx] = opp_act_arr[i]
            self.opp_next_valid[idx] = opp_val_arr[i]

            self.cursor = (self.cursor + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
        self.total_added += n
        return n

    def append_arrays(
        self,
        states: np.ndarray,
        policies: np.ndarray,
        wdl: np.ndarray,
        hq_hp: np.ndarray,
        policy_mask: np.ndarray,
        legal_masks: np.ndarray | None = None,
        short_term_v: np.ndarray | None = None,
        opp_next_act: np.ndarray | None = None,
        opp_next_valid: np.ndarray | None = None,
        td_returns: np.ndarray | None = None,
    ) -> int:
        """Bulk-append chronological arrays into the FIFO ring buffer."""
        n = int(len(states))
        if n == 0:
            return 0
        if n > self.capacity:
            cut = n - self.capacity
            states = states[cut:]
            policies = policies[cut:]
            wdl = wdl[cut:]
            hq_hp = hq_hp[cut:]
            policy_mask = policy_mask[cut:]
            if legal_masks is not None:
                legal_masks = legal_masks[cut:]
            if short_term_v is not None:
                short_term_v = short_term_v[cut:]
            if opp_next_act is not None:
                opp_next_act = opp_next_act[cut:]
            if opp_next_valid is not None:
                opp_next_valid = opp_next_valid[cut:]
            if td_returns is not None:
                td_returns = td_returns[cut:]
            n = self.capacity

        if legal_masks is None:
            legal_masks = encode_full.legal_policy_masks_batch(states)
        occ_arr, surv_arr, bhq_arr = compute_battle_aux_batch(states)
        if short_term_v is None:
            short_term_v = np.where(wdl == 0, 1.0, np.where(wdl == 2, -1.0, 0.0)).astype(np.float32)
        if td_returns is None:
            td_returns = np.where(wdl == 0, 1.0, np.where(wdl == 2, -1.0, 0.0)).astype(np.float32)
        if opp_next_act is None or opp_next_valid is None:
            opp_next_act = np.full(n, -1, dtype=np.int16)
            opp_next_valid = np.zeros(n, dtype=np.uint8)

        first = min(n, self.capacity - self.cursor)
        c0 = self.cursor
        self.states[c0: c0 + first] = states[:first]
        self.policies[c0: c0 + first] = policies[:first]
        self.wdl[c0: c0 + first] = wdl[:first]
        self.hq_hp[c0: c0 + first] = hq_hp[:first]
        self.legal_masks[c0: c0 + first] = legal_masks[:first]
        self.policy_mask[c0: c0 + first] = policy_mask[:first]
        self.battle_occ[c0: c0 + first] = occ_arr[:first]
        self.battle_surv[c0: c0 + first] = surv_arr[:first]
        self.battle_hq_dmg[c0: c0 + first] = bhq_arr[:first]
        self.short_term_v[c0: c0 + first] = short_term_v[:first]
        self.td_returns[c0: c0 + first] = td_returns[:first]
        self.opp_next_act[c0: c0 + first] = opp_next_act[:first]
        self.opp_next_valid[c0: c0 + first] = opp_next_valid[:first]

        rem = n - first
        if rem > 0:
            self.states[:rem] = states[first:]
            self.policies[:rem] = policies[first:]
            self.wdl[:rem] = wdl[first:]
            self.hq_hp[:rem] = hq_hp[first:]
            self.legal_masks[:rem] = legal_masks[first:]
            self.policy_mask[:rem] = policy_mask[first:]
            self.battle_occ[:rem] = occ_arr[first:]
            self.battle_surv[:rem] = surv_arr[first:]
            self.battle_hq_dmg[:rem] = bhq_arr[first:]
            self.short_term_v[:rem] = short_term_v[first:]
            self.td_returns[:rem] = td_returns[first:]
            self.opp_next_act[:rem] = opp_next_act[first:]
            self.opp_next_valid[:rem] = opp_next_valid[first:]

        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)
        return n

    def extract_recent(self, n_samples: int) -> dict[str, np.ndarray]:
        """Extract the newest `n_samples` in chronological order (oldest -> newest)."""
        k = max(0, min(int(n_samples), self.size))
        if k == 0:
            return {
                "states": np.empty((0, defs.STATE_LEN), dtype=np.int8),
                "policies": np.empty((0, encode_full.POLICY_SIZE), dtype=np.float32),
                "wdl": np.empty(0, dtype=np.int8),
                "hq_hp": np.empty((0, 2), dtype=np.float32),
                "policy_mask": np.empty(0, dtype=np.float32),
                "short_term_v": np.empty(0, dtype=np.float32),
                "td_returns": np.empty(0, dtype=np.float32),
                "opp_next_act": np.empty(0, dtype=np.int16),
                "opp_next_valid": np.empty(0, dtype=np.uint8),
            }
        start = (self.cursor - k) % self.capacity
        if start + k <= self.capacity:
            sl = slice(start, start + k)
            return {
                "states": self.states[sl].copy(),
                "policies": self.policies[sl].copy(),
                "wdl": self.wdl[sl].copy(),
                "hq_hp": self.hq_hp[sl].copy(),
                "policy_mask": self.policy_mask[sl].copy(),
                "short_term_v": self.short_term_v[sl].copy(),
                "td_returns": self.td_returns[sl].copy(),
                "opp_next_act": self.opp_next_act[sl].copy(),
                "opp_next_valid": self.opp_next_valid[sl].copy(),
            }
        first = self.capacity - start
        second = k - first
        return {
            "states": np.concatenate((self.states[start:], self.states[:second]), axis=0),
            "policies": np.concatenate((self.policies[start:], self.policies[:second]), axis=0),
            "wdl": np.concatenate((self.wdl[start:], self.wdl[:second]), axis=0),
            "hq_hp": np.concatenate((self.hq_hp[start:], self.hq_hp[:second]), axis=0),
            "policy_mask": np.concatenate((self.policy_mask[start:], self.policy_mask[:second]), axis=0),
            "short_term_v": np.concatenate((self.short_term_v[start:], self.short_term_v[:second]), axis=0),
            "td_returns": np.concatenate((self.td_returns[start:], self.td_returns[:second]), axis=0),
            "opp_next_act": np.concatenate((self.opp_next_act[start:], self.opp_next_act[:second]), axis=0),
            "opp_next_valid": np.concatenate((self.opp_next_valid[start:], self.opp_next_valid[:second]), axis=0),
        }

    def sample_indices(
        self,
        batch_size: int,
        rng: np.random.Generator,
        recency_power: float = 0.75,
    ) -> np.ndarray:
        """
        Sample from the newest `active_window_size()` entries of the FIFO ring-buffer
        with gentle recency bias (`recency_power < 1` favors fresher data; `1.0` = uniform).
        """
        win = self.active_window_size()
        if win <= 1:
            return np.zeros(batch_size, dtype=np.int64)
        newest = (self.cursor - 1) % self.capacity
        if recency_power == 1.0:
            ages = rng.integers(0, win, size=batch_size)
            return (newest - ages) % self.capacity
        # age=0 is newest (cursor-1), age=win-1 is oldest in active window
        u = rng.random(batch_size)
        ages = (np.power(u, 1.0 / recency_power) * win).astype(np.int64)
        ages = np.clip(ages, 0, win - 1)
        return (newest - ages) % self.capacity

    def save_to_dir(self, buf_dir: Path) -> None:
        buf_dir.mkdir(parents=True, exist_ok=True)
        n = self.size
        np.save(buf_dir / "states.npy", self.states[:n])
        np.save(buf_dir / "policies.npy", self.policies[:n])
        np.save(buf_dir / "wdl.npy", self.wdl[:n])
        np.save(buf_dir / "hq_hp.npy", self.hq_hp[:n])
        np.save(buf_dir / "legal_masks.npy", self.legal_masks[:n])
        np.save(buf_dir / "policy_mask.npy", self.policy_mask[:n])
        meta = {
            "size": int(self.size),
            "cursor": int(self.cursor),
            "capacity": int(self.capacity),
            "total_added": int(self.total_added),
            "state_len": int(defs.STATE_LEN),
            "policy_size": int(encode_full.POLICY_SIZE),
        }
        (buf_dir / "buffer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_from_dir(self, buf_dir: Path) -> None:
        meta = json.loads((buf_dir / "buffer_meta.json").read_text(encoding="utf-8"))
        if int(meta["state_len"]) != defs.STATE_LEN or int(meta["policy_size"]) != encode_full.POLICY_SIZE:
            raise ValueError(
                f"Incompatible replay buffer dimensions: state_len={meta['state_len']} (cur {defs.STATE_LEN}), "
                f"policy_size={meta['policy_size']} (cur {encode_full.POLICY_SIZE})"
            )
        n = min(int(meta["size"]), self.capacity)
        self.states[:n] = np.load(buf_dir / "states.npy")[:n]
        self.policies[:n] = np.load(buf_dir / "policies.npy")[:n]
        self.wdl[:n] = np.load(buf_dir / "wdl.npy")[:n]
        self.hq_hp[:n] = np.load(buf_dir / "hq_hp.npy")[:n]
        self.legal_masks[:n] = np.load(buf_dir / "legal_masks.npy")[:n]
        self.policy_mask[:n] = np.load(buf_dir / "policy_mask.npy")[:n]
        self.size = n
        self.cursor = int(meta["cursor"]) % self.capacity
        self.total_added = int(meta.get("total_added", n))

    def load_from_shards(
        self,
        shards_dir: Path,
        max_iter: int | None = None,
        total_added: int | None = None,
        strict_tiles_hash: bool = False,
    ) -> tuple[dict, list[str]]:
        """Restore the newest `capacity` samples from immutable per-iteration shards."""
        arrs, summary, warns = load_shards_concat(
            shards_dir,
            min_iter=0,
            max_iter=max_iter,
            max_samples_tail=self.capacity,
            strict_tiles_hash=strict_tiles_hash,
        )
        self.size = 0
        self.cursor = 0
        self.append_arrays(
            arrs["states"],
            arrs["policies"],
            arrs["wdl"],
            arrs["hq_hp"],
            arrs["policy_mask"],
            legal_masks=None,
            short_term_v=arrs.get("short_term_v"),
            opp_next_act=arrs.get("opp_next_act"),
            opp_next_valid=arrs.get("opp_next_valid"),
            td_returns=arrs.get("td_returns"),
        )
        self.total_added = int(total_added) if (total_added is not None and total_added >= self.size) else self.size
        return summary, warns


def generate_selfplay_games(
    model: HexHybridNet,
    device: torch.device,
    buffer: ReplayBuffer,
    n_games: int,
    parallel_games: int,
    full_cfg: GumbelConfig,
    fast_cfg: GumbelConfig | None = None,
    full_search_prob: float = 0.25,
    seed: int = 42,
    hist_model: HexHybridNet | None = None,
    hist_prob: float = 0.0,
    hist_cfg: GumbelConfig | None = None,
    td_lambda: float = 0.92,
) -> dict[str, float]:
    """
    Run `n_games` parallel GPU-batched Gumbel AlphaZero self-play games with:
      * optional KataGo Playout Cap Randomization (`fast_cfg` + `full_search_prob`),
      * optional Historical / Anchor opponent games (`hist_model` + `hist_prob`):
        for the historical opponent's moves, `policy_mask` is STRICTLY 0.0 (and
        `opp_next_valid` is masked to 0 for those games) so Policy & E5 only learn
        from the current `model`, while Value (WDL/HQ) and E1/E4 gain diverse coverage.
    """
    rng = np.random.default_rng(seed)
    n_slots = min(n_games, parallel_games)
    use_cap_rand = fast_cfg is not None and 0.0 < full_search_prob < 1.0
    use_hist = hist_model is not None and hist_prob > 0.0
    eff_hist_cfg = hist_cfg or fast_cfg or full_cfg

    alive = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    slot_states = np.zeros((n_slots, defs.STATE_LEN), dtype=np.int8)
    slot_active = [True] * n_slots
    slot_hist_owner = [0] * n_slots  # 0 = pure self-play, OWNER_P1 or OWNER_P2 = hist_model seat
    slot_hist_s: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    slot_hist_p: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    slot_hist_pl: list[list[int]] = [[] for _ in range(n_slots)]
    slot_hist_pm: list[list[float]] = [[] for _ in range(n_slots)]
    slot_hist_rv: list[list[float]] = [[] for _ in range(n_slots)]
    slot_hist_act: list[list[int]] = [[] for _ in range(n_slots)]

    # Stratified schedule covering all N_ARMIES x N_ARMIES matchups (incl. mirrors) evenly
    n_pairs = defs.N_ARMIES * defs.N_ARMIES
    matchup_sched: list[tuple[int, int]] = []
    while len(matchup_sched) < n_games:
        perm = rng.permutation(n_pairs)
        for p in perm:
            matchup_sched.append((int(p) // defs.N_ARMIES, int(p) % defs.N_ARMIES))

    # Balanced historical-opponent seat schedule (equal P1/P2 seats, randomly distributed)
    hist_owner_sched = np.zeros(n_games, dtype=np.int8)
    if use_hist:
        n_hist = int(round(n_games * min(1.0, max(0.0, hist_prob))))
        n_hist = min(n_games, max(0, (n_hist // 2) * 2))
        if n_hist > 0:
            chosen_idx = rng.choice(n_games, size=n_hist, replace=False)
            half = n_hist // 2
            hist_owner_sched[chosen_idx[:half]] = defs.OWNER_P1
            hist_owner_sched[chosen_idx[half:]] = defs.OWNER_P2

    games_started = 0
    for s in range(n_slots):
        a1, a2 = matchup_sched[games_started]
        slot_hist_owner[s] = int(hist_owner_sched[games_started])
        est.new_game_armies(slot_states[s], int(rng.integers(1, 2**31 - 1)), a1, a2)
        games_started += 1

    games_done = 0
    samples_added = 0
    full_moves = 0
    fast_moves = 0
    hist_moves = 0
    hist_games = 0
    hist_actor_score = 0.0
    p1_wins = p2_wins = draws = 0
    heg_vs_bor_games = 0
    heg_vs_bor_wins = 0.0
    total_turns = 0
    t0 = time.perf_counter()

    while games_done < n_games:
        active_idx = [s for s in range(n_slots) if slot_active[s]]
        if not active_idx:
            break

        if use_hist:
            hist_slots = [
                slot
                for slot in active_idx
                if slot_hist_owner[slot] != 0
                and int(slot_states[slot][defs.META_PLAYER]) == slot_hist_owner[slot]
            ]
            actor_slots = [
                slot
                for slot in active_idx
                if slot_hist_owner[slot] == 0
                or int(slot_states[slot][defs.META_PLAYER]) != slot_hist_owner[slot]
            ]
        else:
            hist_slots = []
            actor_slots = active_idx

        if use_cap_rand and actor_slots:
            is_full = rng.random(len(actor_slots)) < full_search_prob
            full_slots = [slot for slot, flag in zip(actor_slots, is_full) if flag]
            fast_slots = [slot for slot, flag in zip(actor_slots, is_full) if not flag]
        else:
            full_slots = actor_slots
            fast_slots = []

        step_results: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []

        if full_slots:
            acts_f, pi_f, rv_f = gumbel_search_batch(
                slot_states[full_slots], model, device, rng, cfg=full_cfg
            )
            full_moves += len(full_slots)
            for li, slot in enumerate(full_slots):
                step_results.append((slot, acts_f[li], pi_f[li], 1.0, float(rv_f[li])))

        if fast_slots:
            acts_q, pi_q, rv_q = gumbel_search_batch(
                slot_states[fast_slots], model, device, rng, cfg=fast_cfg
            )
            fast_moves += len(fast_slots)
            for li, slot in enumerate(fast_slots):
                step_results.append((slot, acts_q[li], pi_q[li], 0.0, float(rv_q[li])))

        if hist_slots:
            assert hist_model is not None
            acts_h, pi_h, rv_h = gumbel_search_batch(
                slot_states[hist_slots], hist_model, device, rng, cfg=eff_hist_cfg
            )
            hist_moves += len(hist_slots)
            for li, slot in enumerate(hist_slots):
                # STRICT policy_mask = 0.0 on historical opponent's moves!
                step_results.append((slot, acts_h[li], pi_h[li], 0.0, float(rv_h[li])))

        for slot, act, pi, p_mask, r_val in step_results:
            st = slot_states[slot]
            cur_player = int(st[defs.META_PLAYER])
            slot_hist_s[slot].append(st.copy())
            slot_hist_p[slot].append(pi.copy())
            slot_hist_pl[slot].append(cur_player)
            slot_hist_pm[slot].append(p_mask)
            slot_hist_rv[slot].append(r_val)
            slot_hist_act[slot].append(int(encode_full.action_to_policy_idx(act)))

            rules.step_action(st, act, alive, prebattle, dummy_log, 0)

            if st[defs.META_DONE] != 0 or len(slot_hist_s[slot]) >= 420:
                if st[defs.META_DONE] != 0:
                    w = int(st[defs.META_WINNER])
                    hp1 = float(rules.hq_hp(st, defs.OWNER_P1)) / 20.0
                    hp2 = float(rules.hq_hp(st, defs.OWNER_P2)) / 20.0
                    is_hist_game = slot_hist_owner[slot] != 0
                    samples_added += buffer.add_game(
                        slot_hist_s[slot],
                        slot_hist_p[slot],
                        slot_hist_pl[slot],
                        slot_hist_pm[slot],
                        w,
                        hp1,
                        hp2,
                        game_root_vals=slot_hist_rv[slot],
                        game_action_idxs=slot_hist_act[slot],
                        zero_opp_next=is_hist_game,
                        td_lambda=td_lambda,
                    )
                    if is_hist_game:
                        hist_games += 1
                        actor_seat = defs.OWNER_P2 if slot_hist_owner[slot] == defs.OWNER_P1 else defs.OWNER_P1
                        if w == actor_seat:
                            hist_actor_score += 1.0
                        elif w == defs.WINNER_DRAW:
                            hist_actor_score += 0.5
                    if w == defs.OWNER_P1:
                        p1_wins += 1
                    elif w == defs.OWNER_P2:
                        p2_wins += 1
                    else:
                        draws += 1
                    a1 = int(st[defs.META_ARMY_P1])
                    a2 = int(st[defs.META_ARMY_P2])
                    if (a1 == defs.ARMY_HEGEMONY and a2 == defs.ARMY_BORGO) or (a1 == defs.ARMY_BORGO and a2 == defs.ARMY_HEGEMONY):
                        heg_vs_bor_games += 1
                        heg_owner = defs.OWNER_P1 if a1 == defs.ARMY_HEGEMONY else defs.OWNER_P2
                        if w == heg_owner:
                            heg_vs_bor_wins += 1.0
                        elif w == defs.WINNER_DRAW:
                            heg_vs_bor_wins += 0.5
                    total_turns += int(st[defs.META_TURN])
                    games_done += 1

                slot_hist_s[slot].clear()
                slot_hist_p[slot].clear()
                slot_hist_pl[slot].clear()
                slot_hist_pm[slot].clear()
                slot_hist_rv[slot].clear()
                slot_hist_act[slot].clear()

                if games_started < n_games:
                    a1, a2 = matchup_sched[games_started]
                    slot_hist_owner[slot] = int(hist_owner_sched[games_started])
                    est.new_game_armies(slot_states[slot], int(rng.integers(1, 2**31 - 1)), a1, a2)
                    games_started += 1
                else:
                    slot_active[slot] = False

    dt = time.perf_counter() - t0
    return {
        "games": float(games_done),
        "samples": float(samples_added),
        "full_moves": float(full_moves),
        "fast_moves": float(fast_moves),
        "hist_moves": float(hist_moves),
        "hist_games": float(hist_games),
        "hist_actor_wr": hist_actor_score / max(1, hist_games) if hist_games > 0 else float("nan"),
        "sec": dt,
        "games_per_min": games_done / max(dt / 60.0, 1e-6),
        "avg_turns": total_turns / max(1, games_done),
        "p1_win_rate": p1_wins / max(1, games_done),
        "draw_rate": draws / max(1, games_done),
        "heg_vs_bor_rate": heg_vs_bor_wins / max(1, heg_vs_bor_games),
    }


def _update_ema_inplace(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    """In-place EMA update (preserves GPU tensor addresses -> 100% CUDA-Graph safe!)."""
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
            p_ema.mul_(decay).add_(p_src, alpha=1.0 - decay)
        for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
            b_ema.copy_(b_src)


def train_on_buffer(
    model: HexHybridNet,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    device: torch.device,
    steps: int,
    batch_size: int,
    rng: np.random.Generator,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    use_c6_aug: bool = True,
    recency_power: float = 0.75,
    value_weight: float = 0.75,
    wdl_label_smoothing: float = 0.05,
    wdl_q_ratio: float = 0.0,
    battle_aux_weight: float = 0.10,
    st_val_weight: float = 0.20,
    opp_aux_weight: float = 0.15,
) -> dict[str, float]:
    model.train()
    use_v3_aux = model.arch_version >= 3
    acc = {"loss": 0.0, "policy_loss": 0.0, "wdl_loss": 0.0, "hq_loss": 0.0, "grad_norm": 0.0}
    with torch.no_grad():
        init_params = [p.detach().float().clone() for p in model.parameters() if p.requires_grad]
        w_norm = float(torch.sqrt(sum((p * p).sum() for p in init_params)).item())

    for _ in range(steps):
        idx = buffer.sample_indices(batch_size, rng, recency_power=recency_power)
        states_b = buffer.states[idx]
        pol_b = buffer.policies[idx]
        mask_b = buffer.legal_masks[idx]
        occ_b = buffer.battle_occ[idx]
        surv_b = buffer.battle_surv[idx]
        opp_b = buffer.opp_next_act[idx]
        if use_c6_aug:
            if use_v3_aux:
                states_b, pol_b, mask_b, occ_b, surv_b, opp_b = augment_batch_c6_with_aux(
                    states_b, pol_b, mask_b, occ_b, surv_b, opp_b, rng
                )
            else:
                states_b, pol_b, mask_b = encode_full.augment_batch_c6(states_b, pol_b, mask_b, rng)

        encoded = encode_full.encode_states(states_b, include_v4=(model.arch_version >= 4))
        target_pol = torch.from_numpy(pol_b).to(device, non_blocking=True)
        wdl_idx_np = buffer.wdl[idx].astype(np.int64)
        if wdl_q_ratio > 0.0:
            # Blend terminal WDL (with label smoothing) and TD(lambda) search-bootstrapped WDL
            qr = float(min(1.0, max(0.0, wdl_q_ratio)))
            eps = float(wdl_label_smoothing)
            y_z = np.full((len(idx), 3), eps / 3.0, dtype=np.float32)
            y_z[np.arange(len(idx)), wdl_idx_np] += 1.0 - eps
            g_td = np.clip(buffer.td_returns[idx], -1.0, 1.0).astype(np.float32)
            d_base = 0.03 * (1.0 - np.abs(g_td))
            y_td = np.empty((len(idx), 3), dtype=np.float32)
            y_td[:, 0] = (1.0 - d_base) * 0.5 * (1.0 + g_td)
            y_td[:, 1] = d_base
            y_td[:, 2] = (1.0 - d_base) * 0.5 * (1.0 - g_td)
            target_wdl = torch.from_numpy((1.0 - qr) * y_z + qr * y_td).to(device, non_blocking=True)
        else:
            target_wdl = torch.from_numpy(wdl_idx_np).to(device, non_blocking=True)
        target_hq = torch.from_numpy(buffer.hq_hp[idx]).to(device, non_blocking=True)
        legal_mask = torch.from_numpy(mask_b).to(device, non_blocking=True)
        pol_mask = torch.from_numpy(buffer.policy_mask[idx]).to(device, non_blocking=True)

        t_occ = torch.from_numpy(occ_b).to(device, non_blocking=True) if use_v3_aux else None
        t_surv = torch.from_numpy(surv_b).to(device, non_blocking=True) if use_v3_aux else None
        t_bhq = torch.from_numpy(buffer.battle_hq_dmg[idx]).to(device, non_blocking=True) if use_v3_aux else None
        t_stv = torch.from_numpy(buffer.short_term_v[idx]).to(device, non_blocking=True) if use_v3_aux else None
        t_opp = torch.from_numpy(opp_b.astype(np.int64)).to(device, non_blocking=True) if use_v3_aux else None
        t_oppv = torch.from_numpy(buffer.opp_next_valid[idx]).to(device, non_blocking=True) if use_v3_aux else None

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.forward_train_encoded(encoded, device) if use_v3_aux else model.forward_encoded(encoded, device)
            loss, m = compute_az_loss(
                out,
                target_pol,
                target_wdl,
                target_hq,
                legal_mask=legal_mask,
                policy_mask=pol_mask,
                value_weight=value_weight,
                wdl_label_smoothing=wdl_label_smoothing,
                battle_occ=t_occ,
                battle_surv=t_surv,
                battle_hq_dmg=t_bhq,
                short_term_v=t_stv,
                opp_next_act=t_opp,
                opp_next_valid=t_oppv,
                battle_aux_weight=battle_aux_weight,
                st_val_weight=st_val_weight,
                opp_aux_weight=opp_aux_weight,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

        for k in ("loss", "policy_loss", "wdl_loss", "hq_loss"):
            acc[k] += m[k]
        acc["grad_norm"] += gn

    for k in acc:
        acc[k] /= max(1, steps)
    with torch.no_grad():
        cur_params = [p.detach().float() for p in model.parameters() if p.requires_grad]
        dw_norm = float(torch.sqrt(sum(((a - b) * (a - b)).sum() for a, b in zip(cur_params, init_params))).item())
    acc["rel_dw_pct"] = 100.0 * dw_norm / max(w_norm, 1e-8)
    return acc


def _resolve_resume_paths(resume_arg: str) -> tuple[Path, Path, Path]:
    """
    Accept a run directory, a `train_state.json` manifest, or a `.pt` training
    checkpoint path and return `(run_dir, state_pt_path, buffer_dir)`.
    """
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Resume target does not exist: {p}")
    if p.is_dir():
        run_dir = p
        manifest = run_dir / "train_state.json"
        if manifest.exists():
            info = json.loads(manifest.read_text(encoding="utf-8"))
            pt_path = run_dir / info.get("checkpoint_file", "train_state_latest.pt")
            buf_dir = run_dir / info.get("buffer_dir", "buffer_ckpt")
            return run_dir, pt_path, buf_dir
        return run_dir, run_dir / "train_state_latest.pt", run_dir / "buffer_ckpt"
    if p.suffix.lower() == ".json":
        run_dir = p.parent
        info = json.loads(p.read_text(encoding="utf-8"))
        pt_path = run_dir / info.get("checkpoint_file", "train_state_latest.pt")
        buf_dir = run_dir / info.get("buffer_dir", "buffer_ckpt")
        return run_dir, pt_path, buf_dir
    # Direct `.pt` training state file
    return p.parent, p, p.parent / "buffer_ckpt"


def _verify_resume_compatibility(ckpt: dict, strict_tiles_hash: bool = False) -> list[str]:
    """Check engine_meta & state_dict compatibility of a training-resume checkpoint."""
    cur = engine_metadata()
    meta = ckpt.get("engine_meta", {})
    errors: list[str] = []
    warnings: list[str] = []

    if not meta:
        errors.append("Brak 'engine_meta' w pliku wznowienia treningu.")
    else:
        for key, label in (
            ("layout_version", "LAYOUT_VERSION"),
            ("state_len", "STATE_LEN"),
            ("tile_feat_dim", "TILE_FEAT_DIM"),
            ("global_feat_dim", "GLOBAL_FEAT_DIM"),
            ("policy_size", "POLICY_SIZE"),
            ("n_deck_types", "N_DECK_TYPES"),
        ):
            if int(meta.get(key, -1)) != int(cur[key]):
                errors.append(f"{label}: checkpoint={meta.get(key)} != obecny={cur[key]}")
        saved_hash = meta.get("tiles_sha256")
        if saved_hash != cur["tiles_sha256"]:
            msg = f"tiles_sha256 różni się (checkpoint={saved_hash} != obecny={cur['tiles_sha256']})"
            if strict_tiles_hash:
                errors.append(msg)
            else:
                warnings.append(msg)

    if "model_state_dict" not in ckpt or "optimizer_state_dict" not in ckpt:
        errors.append("Plik nie jest pełnym checkpointem treningowym (brak model/optimizer_state_dict).")

    if errors:
        raise ValueError("Niezgodny checkpoint treningowy do wznowienia: " + "; ".join(errors))
    return warnings


def _save_training_checkpoint(
    run_dir: Path,
    iteration: int,
    total_iterations: int,
    model: HexHybridNet,
    actor_model: HexHybridNet,
    best_model: HexHybridNet | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    buffer: ReplayBuffer,
    train_rng: np.random.Generator,
    model_config: dict,
    best_s3_score: float,
    best_overall_score: float = 0.0,
    keep_snapshot: bool = False,
    use_shards: bool = True,
    best_ckpt_path: Path | None = None,
) -> Path:
    meta = engine_metadata()
    if best_model is not None:
        best_sd = best_model.state_dict()
    elif best_ckpt_path is not None and best_ckpt_path.exists():
        best_sd = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    else:
        best_sd = actor_model.state_dict()
    payload = {
        "format": "nhex_selfplay_resume_v2",
        "iteration": int(iteration),
        "total_iterations": int(total_iterations),
        "model_state_dict": model.state_dict(),
        "actor_state_dict": actor_model.state_dict(),
        "best_state_dict": best_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "train_rng_state": train_rng.bit_generator.state,
        "model_config": model_config,
        "engine_meta": meta,
        "best_s3_score": float(best_s3_score),
        "best_overall_score": float(best_overall_score),
        "total_samples_seen": int(buffer.total_added),
    }

    latest_pt = run_dir / "train_state_latest.pt"
    tmp_pt = run_dir / "train_state_latest.pt.tmp"
    torch.save(payload, tmp_pt)
    tmp_pt.replace(latest_pt)

    if keep_snapshot:
        snap_pt = run_dir / f"train_state_it{iteration:03d}.pt"
        torch.save(payload, snap_pt)

    buf_dir_name = ""
    if not use_shards:
        buf_dir = run_dir / "buffer_ckpt"
        buffer.save_to_dir(buf_dir)
        buf_dir_name = buf_dir.name

    manifest = {
        "format": "nhex_selfplay_resume_v2",
        "iteration": int(iteration),
        "total_iterations": int(total_iterations),
        "checkpoint_file": latest_pt.name,
        "shards_dir": "shards" if use_shards else "",
        "buffer_dir": buf_dir_name,
        "buffer_size": int(buffer.size),
        "active_window": int(buffer.active_window_size()),
        "total_samples_seen": int(buffer.total_added),
        "best_s3_score": float(best_s3_score),
        "model_config": model_config,
        "engine_meta": meta,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path = run_dir / "train_state.json"
    tmp_json = run_dir / "train_state.json.tmp"
    tmp_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_json.replace(manifest_path)
    return manifest_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optimized Gumbel AlphaZero self-play for HexHybridNet")
    p.add_argument("--init-checkpoint", type=str, default="")
    p.add_argument(
        "--preset",
        type=str,
        default="medium",
        choices=tuple(MODEL_PRESETS),
        help="Model preset when starting from random weights (compact / medium / large)",
    )
    p.add_argument(
        "--arch-version",
        type=int,
        default=None,
        choices=(1, 2, 3, 4),
        help="Override HexHybridNet arch_version when starting from random weights (3=v3, 4=v4 tactical planes)",
    )
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="Resume training from a run directory, train_state.json, or train_state_*.pt file",
    )
    p.add_argument("--strict-tiles-hash", action="store_true", help="Fail resume if tiles_sha256 changed")
    p.add_argument("--save-state-every", type=int, default=5, help="Save full resumable training state every N iters")
    p.add_argument("--run-dir", type=str, default="")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--iterations", type=int, default=25)
    p.add_argument(
        "--lr-schedule-iters",
        type=int,
        default=0,
        help="Total cosine LR schedule horizon (0 = use --iterations; set e.g. 300 for multi-session runs)",
    )
    p.add_argument("--games-per-iter", type=int, default=192)
    p.add_argument("--warmup-games", type=int, default=384, help="On-policy buffer warmup games before Iter 1")
    p.add_argument("--parallel-games", type=int, default=64)
    p.add_argument("--num-simulations", type=int, default=32)
    p.add_argument("--max-considered", type=int, default=16)
    p.add_argument("--fast-simulations", type=int, default=8)
    p.add_argument("--fast-considered", type=int, default=6)
    p.add_argument("--full-search-prob", type=float, default=0.25)

    p.add_argument("--buffer-capacity", type=int, default=500_000, help="Max KataGo sliding window size (W_max)")
    p.add_argument("--min-window", type=int, default=120_000, help="Initial KataGo sliding window size (W_min)")
    p.add_argument("--window-alpha", type=float, default=0.75, help="KataGo power-law window exponent (0 = fixed)")
    p.add_argument("--no-shards", action="store_true", help="Disable per-iteration shards/iter_XXXX.npz saving")
    p.add_argument("--gumbel-scale", type=float, default=0.65, help="Opening Gumbel noise scale (full search)")
    p.add_argument("--gumbel-late-scale", type=float, default=0.20, help="Late-game Gumbel scale (turn >= 12)")
    p.add_argument("--gumbel-final-scale", type=float, default=0.05, help="Final/overtime/battle-choice Gumbel scale")
    p.add_argument("--recency-power", type=float, default=0.80, help="Recency sampling bias (<1 favors fresher data)")
    p.add_argument("--replay-ratio", type=float, default=2.0, help="Target gradient samples per new self-play sample")
    p.add_argument("--train-steps", type=int, default=0, help="If >0 overrides dynamic replay-ratio step count")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--lr-warmup-iters", type=int, default=0, help="Linear LR warmup iterations from 0.2x->1.0x lr before cosine")
    p.add_argument(
        "--override-lr",
        action="store_true",
        help="On --resume, override optimizer LR and rebuild cosine schedule using --lr, --min-lr, and --lr-schedule-iters",
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--value-weight", type=float, default=0.75, help="WDL value loss weight (reduces value overfit)")
    p.add_argument("--wdl-label-smoothing", type=float, default=0.05, help="WDL label smoothing (prevents overconfident |v|>0.9)")
    p.add_argument("--wdl-q-ratio", type=float, default=0.0, help="TD(lambda) search-value bootstrap blend ratio in WDL target (0=pure terminal z, e.g. 0.25)")
    p.add_argument("--td-lambda", type=float, default=0.92, help="TD(lambda) decay factor for bootstrapped WDL returns")
    p.add_argument("--battle-aux-weight", type=float, default=0.10, help="v3 E1 Battle-Outcome aux loss weight (0 to disable)")
    p.add_argument("--st-val-weight", type=float, default=0.20, help="v3 E4 Short-Term Value (+8) aux loss weight (0 to disable)")
    p.add_argument("--opp-aux-weight", type=float, default=0.15, help="v3 E5 Opponent Next-Cell aux loss weight (0 to disable)")
    p.add_argument("--ema-decay", type=float, default=0.70, help="Actor EMA decay per iteration (0=always latest)")
    p.add_argument("--hist-prob", type=float, default=0.15, help="Fraction of self-play games vs historical/anchor opponent (0 to disable)")
    p.add_argument("--hist-pool-size", type=int, default=12, help="Max rolling historical snapshots kept in hist_pool/")
    p.add_argument("--hist-snapshot-every", type=int, default=5, help="Add actor snapshot to hist_pool/ every N iters")
    p.add_argument("--hist-sims", type=int, default=16, help="MCTS simulations for historical opponent moves (policy_mask=0)")
    p.add_argument("--no-c6-aug", action="store_true")
    p.add_argument("--no-cuda-graphs", action="store_true")

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--eval-sims", type=int, default=24)
    p.add_argument("--promote-threshold", type=float, default=0.54)
    p.add_argument(
        "--no-eval-best",
        action="store_true",
        help="Skip vsBest evaluation & best_model GPU slot; evaluate only against static targets (Anchor/S2 & S3)",
    )
    p.add_argument(
        "--reset-eval-records",
        action="store_true",
        help="On --resume, reset saved best_s3_score & best_overall_score to 0.0 (useful after changing Anchor/S3)",
    )
    p.add_argument(
        "--anchor-checkpoint",
        type=str,
        default="",
        help="Optional frozen anchor checkpoint (.pt) replacing SearchBot(d=2) in evaluation",
    )
    p.add_argument(
        "--async-eval",
        action="store_true",
        help="Run candidate evaluation in a persistent GIL-free child process with bounded LIFO queue",
    )
    p.add_argument("--eval-threads", type=int, default=4, help="CPU/Numba thread cap for async evaluator")
    p.add_argument("--eval-queue-size", type=int, default=4, help="Bounded LIFO queue capacity (3..5)")
    p.add_argument(
        "--eval-low-priority",
        action="store_true",
        help="Run async evaluator worker at BELOW_NORMAL priority on Windows (may starve under heavy self-play)",
    )
    p.add_argument(
        "--eval-drain-all",
        action="store_true",
        help="On training exit, wait for ALL queued async evals instead of evaluating only the newest",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resume_ckpt = None
    resume_buf_dir: Path | None = None
    resume_warnings: list[str] = []
    start_iter = 1

    if args.resume:
        res_run_dir, res_pt, resume_buf_dir = _resolve_resume_paths(args.resume)
        resume_ckpt = torch.load(res_pt, map_location="cpu", weights_only=False)
        resume_warnings = _verify_resume_compatibility(resume_ckpt, strict_tiles_hash=args.strict_tiles_hash)
        run_dir = Path(args.run_dir) if args.run_dir else res_run_dir
        start_iter = int(resume_ckpt["iteration"]) + 1
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(args.run_dir) if args.run_dir else PROJECT_ROOT / "runs" / f"gumbel_az_{ts}"

    run_dir.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if (resume_ckpt is not None and (run_dir / "train.log").exists()) else "w"
    log_f = (run_dir / "train.log").open(log_mode, encoding="utf-8", buffering=1)
    log_lock = threading.Lock()
    async_eval: AsyncEvaluatorClient | None = None

    def log(msg: str) -> None:
        with log_lock:
            print(msg, flush=True)
            log_f.write(msg + "\n")
            log_f.flush()

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None

        if resume_ckpt is not None:
            sd_res = resume_ckpt["model_state_dict"]
            model_config = dict(resume_ckpt["model_config"])
            from ..models.compat import infer_arch_flags, infer_arch_version
            inferred_arch = infer_arch_version(sd_res)
            model_config.setdefault("arch_version", inferred_arch)
            model_config.setdefault("use_cyclic_policy", infer_arch_flags(sd_res, int(model_config["arch_version"]))["use_cyclic_policy"])
            model = HexHybridNet(**model_config).to(device)
            model.load_state_dict(sd_res, strict=True)
            log(f"[resume] Loaded compatible training state from iter {resume_ckpt['iteration']} ({args.resume})")
            for w in resume_warnings:
                log(f"[resume][WARN] {w}")
        elif args.init_checkpoint:
            model, init_ckpt = load_hex_hybrid_checkpoint(args.init_checkpoint, device=device, verify=True)
            model_config = dict(init_ckpt.get("model_config", {}))
            model_config["arch_version"] = model.arch_version
            model_config["use_cyclic_policy"] = model.use_cyclic_policy
            log(f"[init] Verified & loaded warm-start checkpoint: {args.init_checkpoint} (arch_v{model.arch_version}, cyclic={model.use_cyclic_policy})")
        else:
            model_config = get_model_preset(args.preset)
            if args.arch_version is not None:
                model_config["arch_version"] = int(args.arch_version)
            model = HexHybridNet(**model_config).to(device)
            model_config["use_cyclic_policy"] = model.use_cyclic_policy
            log(f"[init] Starting fresh HexHybridNet preset={args.preset} from random weights ({model_config})")

        # Continuous EMA actor generates self-play games (avoids 30-game gating stalls!)
        actor_model = HexHybridNet(**model_config).to(device)
        best_model: HexHybridNet | None = (
            None if (args.async_eval or args.no_eval_best) else HexHybridNet(**model_config).to(device)
        )
        anchor_model_sync: HexHybridNet | None = None
        if resume_ckpt is not None:
            actor_model.load_state_dict(resume_ckpt["actor_state_dict"], strict=True)
            if best_model is not None:
                best_model.load_state_dict(resume_ckpt["best_state_dict"], strict=True)
        else:
            actor_model.load_state_dict(model.state_dict())
            if best_model is not None:
                best_model.load_state_dict(model.state_dict())
        actor_model.eval()
        if best_model is not None:
            best_model.eval()

        if not args.async_eval and args.anchor_checkpoint:
            anchor_model_sync, _ = load_hex_hybrid_checkpoint(args.anchor_checkpoint, device=device, verify=True)
            anchor_model_sync.eval()

        # Lightweight GPU slot(s) for Historical / Anchor Self-Play (policy_mask=0 on opponent moves)
        hist_dir = run_dir / "hist_pool"
        hist_model_slot: HexHybridNet | None = None
        hist_anchor_model: HexHybridNet | None = None
        if args.hist_prob > 0.0:
            hist_dir.mkdir(parents=True, exist_ok=True)
            hist_model_slot = HexHybridNet(**model_config).to(device)
            hist_model_slot.load_state_dict(actor_model.state_dict())
            hist_model_slot.eval()
            if args.anchor_checkpoint:
                if anchor_model_sync is not None:
                    hist_anchor_model = anchor_model_sync
                else:
                    hist_anchor_model, _ = load_hex_hybrid_checkpoint(args.anchor_checkpoint, device=device, verify=True)
                    hist_anchor_model.eval()

        if not args.no_cuda_graphs and device.type == "cuda":
            actor_model.enable_cuda_graphs()
            if best_model is not None:
                best_model.enable_cuda_graphs(buckets=(1, 4, 8, 16, 32, 64))
            if anchor_model_sync is not None:
                anchor_model_sync.enable_cuda_graphs(buckets=(1, 4, 8, 16, 32, 64))
            if hist_model_slot is not None:
                hist_model_slot.enable_cuda_graphs(buckets=(1, 4, 8, 16, 32))
            if hist_anchor_model is not None and hist_anchor_model is not anchor_model_sync:
                hist_anchor_model.enable_cuda_graphs(buckets=(1, 4, 8, 16, 32))

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        lr_horizon = args.lr_schedule_iters if args.lr_schedule_iters > 0 else args.iterations
        wu_iters = max(0, int(args.lr_warmup_iters))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, lr_horizon - wu_iters), eta_min=args.min_lr
        )
        buffer = ReplayBuffer(
            capacity=args.buffer_capacity,
            min_window=args.min_window,
            window_alpha=args.window_alpha,
        )
        train_rng = np.random.default_rng(args.seed + 500)
        shards_dir = run_dir / "shards"
        use_shards = not args.no_shards

        if resume_ckpt is not None:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if args.override_lr:
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr
                    pg["initial_lr"] = args.lr
                target_end = args.lr_schedule_iters if args.lr_schedule_iters > 0 else args.iterations
                rem_horizon = max(1, int(target_end) - int(resume_ckpt["iteration"]))
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=rem_horizon, eta_min=args.min_lr
                )
                log(
                    f"[resume] Overrode LR schedule: lr={args.lr:.1e} -> min_lr={args.min_lr:.1e} "
                    f"over {rem_horizon} remaining iters (until iter {int(resume_ckpt['iteration']) + rem_horizon})"
                )
            else:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
                if args.iterations > scheduler.T_max:
                    scheduler.T_max = int(args.iterations)
            if scaler is not None and resume_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            if "train_rng_state" in resume_ckpt:
                train_rng.bit_generator.state = resume_ckpt["train_rng_state"]
            res_total_seen = resume_ckpt.get("total_samples_seen")
            res_iter = int(resume_ckpt["iteration"])
            if shards_dir.exists() and any(shards_dir.glob("iter_*.npz")):
                s_summary, s_warns = buffer.load_from_shards(
                    shards_dir,
                    max_iter=res_iter,
                    total_added=int(res_total_seen) if res_total_seen is not None else None,
                    strict_tiles_hash=args.strict_tiles_hash,
                )
                for sw in s_warns:
                    log(f"[resume][WARN] {sw}")
                log(
                    f"[resume] Restored ReplayBuffer from {s_summary['n_shards']} shards "
                    f"(iter {s_summary['iter_min']}..{s_summary['iter_max']}): "
                    f"buf={buffer.size:,}, win={buffer.active_window_size():,}, total_seen={buffer.total_added:,}"
                )
            elif resume_buf_dir is not None and (resume_buf_dir / "buffer_meta.json").exists():
                buffer.load_from_dir(resume_buf_dir)
                log(
                    f"[resume] Restored legacy ReplayBuffer: {buffer.size:,} samples "
                    f"(win={buffer.active_window_size():,}, cursor={buffer.cursor:,})"
                )

        full_cfg = GumbelConfig(
            num_simulations=args.num_simulations,
            max_considered_actions=args.max_considered,
            add_gumbel_noise=True,
            gumbel_scale=args.gumbel_scale,
            gumbel_late_scale=args.gumbel_late_scale,
            gumbel_final_scale=args.gumbel_final_scale,
            gumbel_late_turn=12,
            randomize_undrawn=True,
            target_eval_batch=64,
        )
        fast_cfg = (
            GumbelConfig(
                num_simulations=args.fast_simulations,
                max_considered_actions=args.fast_considered,
                add_gumbel_noise=True,
                gumbel_scale=min(args.gumbel_scale, 0.45),
                gumbel_late_scale=min(args.gumbel_late_scale, 0.15),
                gumbel_final_scale=args.gumbel_final_scale,
                gumbel_late_turn=12,
                randomize_undrawn=True,
                target_eval_batch=64,
            )
            if args.full_search_prob < 1.0
            else None
        )

        hist_cfg = (
            GumbelConfig(
                num_simulations=max(4, int(args.hist_sims)),
                max_considered_actions=min(12, args.max_considered),
                add_gumbel_noise=True,
                gumbel_scale=min(args.gumbel_scale, 0.35),
                gumbel_late_scale=min(args.gumbel_late_scale, 0.12),
                gumbel_final_scale=args.gumbel_final_scale,
                gumbel_late_turn=12,
                randomize_undrawn=True,
                target_eval_batch=32,
            )
            if args.hist_prob > 0.0
            else None
        )

        best_ckpt_path = run_dir / "best.pt"
        metrics_path = run_dir / "metrics.csv"

        if resume_ckpt is None:
            torch.save(
                {
                    "model_state_dict": actor_model.state_dict(),
                    "model_config": model_config,
                    "engine_meta": engine_metadata(),
                    "iteration": 0,
                },
                best_ckpt_path,
            )
            with metrics_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        "iter", "sp_games", "sp_sec", "g_per_min", "buf_size", "steps", "lr",
                        "loss", "pol_loss", "wdl_loss", "hq_loss", "draw_rate", "heg_vs_bor",
                        "vs_heur", "vs_search2", "vs_search3", "vs_best",
                    ]
                )
        elif not best_ckpt_path.exists():
            torch.save(
                {
                    "model_state_dict": resume_ckpt["best_state_dict"],
                    "model_config": model_config,
                    "engine_meta": engine_metadata(),
                    "iteration": int(resume_ckpt["iteration"]),
                },
                best_ckpt_path,
            )

        if resume_ckpt is not None and not args.reset_eval_records:
            initial_best_s3 = float(resume_ckpt.get("best_s3_score", 0.0))
            initial_best_overall = float(resume_ckpt.get("best_overall_score", 0.0))
        else:
            initial_best_s3 = 0.0
            initial_best_overall = 0.0
        if args.async_eval:
            async_eval = AsyncEvaluatorClient(
                run_dir=run_dir,
                best_ckpt_path=best_ckpt_path,
                eval_games=args.eval_games,
                eval_sims=args.eval_sims,
                max_considered=min(12, args.max_considered),
                promote_threshold=args.promote_threshold,
                anchor_checkpoint=args.anchor_checkpoint,
                eval_threads=args.eval_threads,
                queue_size=args.eval_queue_size,
                low_priority=args.eval_low_priority,
                use_cuda_graphs=not args.no_cuda_graphs,
                initial_best_s3=initial_best_s3,
                initial_best_overall=initial_best_overall,
                log_fn=log,
            )

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log("=" * 84)
        log(f"Gumbel AlphaZero Self-Play (EMA + FIFO Recency) | run_dir = {run_dir.resolve()}")
        log(
            f"Model: {n_params:,} params | cuda_graphs={not args.no_cuda_graphs and device.type == 'cuda'} | "
            f"C6_aug={not args.no_c6_aug} | ema_decay={args.ema_decay} | recency={args.recency_power} | "
            f"val_w={args.value_weight} wdl_ls={args.wdl_label_smoothing} q_ratio={args.wdl_q_ratio} td_lam={args.td_lambda} c_scale={full_cfg.c_scale}"
        )
        log(
            f"SelfPlay: iters={start_iter}..{args.iterations}, warmup={args.warmup_games}g, games/iter={args.games_per_iter}, "
            f"parallel={args.parallel_games}, full={args.num_simulations}s ({args.full_search_prob*100:.0f}%), "
            f"fast={args.fast_simulations}s, hist={args.hist_prob*100:.0f}%@{args.hist_sims}s (pool={args.hist_pool_size}), "
            f"window={args.min_window:,}->{args.buffer_capacity:,} (a={args.window_alpha}), "
            f"gumbel={args.gumbel_scale}/{args.gumbel_late_scale}/{args.gumbel_final_scale}, shards={use_shards}"
        )
        mid_label = "Anchor" if args.anchor_checkpoint else "S2"
        eval_best_tag = "off" if args.no_eval_best else f"promote>={args.promote_threshold*100:.0f}%"
        log(
            f"Eval: every={args.eval_every}it, games={args.eval_games}g@{args.eval_sims}s, "
            f"vsBest={eval_best_tag}, async={args.async_eval} "
            f"(thr={args.eval_threads}, lifo={args.eval_queue_size}, low_prio={args.eval_low_priority}), "
            f"mid={mid_label}" + (f" ({args.anchor_checkpoint})" if args.anchor_checkpoint else "")
        )
        log("=" * 84)

        if resume_ckpt is None:
            if async_eval is not None:
                # Run Iter 0 baseline asynchronously in parallel with the warmup games!
                async_eval.submit(0, best_ckpt_path, is_baseline=True, delete_after=False)
                best_s3_score = 0.0
                best_overall_score = 0.0
            else:
                # Iter 0 baseline Arena measurement on fixed seeds (sync mode)
                base_model_eval = best_model if best_model is not None else actor_model
                base_bot = EndgameSolverWrapper(
                    GumbelMCTSBot(
                        base_model_eval,
                        device=device,
                        num_simulations=args.eval_sims,
                        max_considered_actions=min(12, args.max_considered),
                        name="AZ-it0",
                    ),
                    name="AZ-it0+S",
                )
                mid_opp = (
                    EndgameSolverWrapper(
                        GumbelMCTSBot(
                            anchor_model_sync,
                            device=device,
                            num_simulations=args.eval_sims,
                            max_considered_actions=min(12, args.max_considered),
                            name="Anchor",
                        ),
                        name="Anchor+S",
                    )
                    if anchor_model_sync is not None
                    else SearchBot(depth=2, beam_width=10)
                )
                b_mid = play_match_batched(base_bot, mid_opp, n_games=args.eval_games, seed=9500)
                b_s3 = play_match_batched(base_bot, SearchBot(depth=3, beam_width=8), n_games=args.eval_games, seed=9700)
                b_ov = 0.5 * (b_mid.osr_k2 + b_s3.osr_k2)
                log(
                    f"[Iter 00/{args.iterations:02d}] Baseline Arena ({args.eval_games}g) -> "
                    f"vs{mid_label}={b_mid.score_a*100:5.1f}%(k2={b_mid.osr_k2*100:4.1f}%,sElo={b_mid.safe_elo_95:+5.0f}) | "
                    f"vsS3={b_s3.score_a*100:5.1f}%(k2={b_s3.osr_k2*100:4.1f}%,sElo={b_s3.safe_elo_95:+5.0f}) | "
                    f"overall_k2={b_ov*100:5.1f}%"
                )
                best_s3_score = b_s3.osr_k2
                best_overall_score = b_ov
                torch.save(
                    {
                        "model_state_dict": base_model_eval.state_dict(),
                        "model_config": model_config,
                        "engine_meta": engine_metadata(),
                        "iteration": 0,
                        "vs_mid": b_mid.score_a * 100.0,
                        "osr_k2_mid": b_mid.osr_k2 * 100.0,
                        "safe_elo_mid": b_mid.safe_elo_95,
                        "mid_label": mid_label,
                        "vs_s3": b_s3.score_a * 100.0,
                        "osr_k2_s3": b_s3.osr_k2 * 100.0,
                        "safe_elo_s3": b_s3.safe_elo_95,
                        "overall_k2": b_ov * 100.0,
                        "overall": 0.5 * (b_mid.score_a + b_s3.score_a) * 100.0,
                    },
                    run_dir / "champion_overall.pt",
                )

            # Save initial snapshot (iter 0) into hist_pool for historical self-play
            if args.hist_prob > 0.0 and hist_model_slot is not None:
                h0 = hist_dir / "hist_it0000.pt"
                if not h0.exists():
                    torch.save(
                        {"model_state_dict": {k: v.detach().cpu() for k, v in actor_model.state_dict().items()}},
                        h0,
                    )

            # Pre-populate ReplayBuffer with pure on-policy self-play games before Iter 1
            if args.warmup_games > 0:
                w_stats = generate_selfplay_games(
                    model=actor_model,
                    device=device,
                    buffer=buffer,
                    n_games=args.warmup_games,
                    parallel_games=args.parallel_games,
                    full_cfg=full_cfg,
                    fast_cfg=fast_cfg,
                    full_search_prob=args.full_search_prob,
                    seed=args.seed + 999,
                    td_lambda=args.td_lambda,
                )
                w_shard_note = ""
                if use_shards and int(w_stats["samples"]) > 0:
                    w_rec = buffer.extract_recent(int(w_stats["samples"]))
                    w_sp = save_shard(
                        shards_dir,
                        iteration=0,
                        states=w_rec["states"],
                        policies=w_rec["policies"],
                        wdl=w_rec["wdl"],
                        hq_hp=w_rec["hq_hp"],
                        policy_mask=w_rec["policy_mask"],
                        extra_meta={"kind": "warmup", "games": int(w_stats["games"])},
                        short_term_v=w_rec["short_term_v"],
                        opp_next_act=w_rec["opp_next_act"],
                        opp_next_valid=w_rec["opp_next_valid"],
                        td_returns=w_rec["td_returns"],
                    )
                    w_shard_note = f" | shard={w_sp.name} ({w_sp.stat().st_size / 1e6:.2f}MB)"
                log(
                    f"[Warmup] Pre-populated buffer with {int(w_stats['games'])} on-policy games -> "
                    f"{buffer.size:,} samples in {w_stats['sec']:.1f}s ({w_stats['games_per_min']:.0f} g/min) | "
                    f"draws={w_stats['draw_rate']*100:.1f}% HegVsBor={w_stats['heg_vs_bor_rate']*100:.0f}%{w_shard_note}"
                )
        else:
            best_s3_score = initial_best_s3
            best_overall_score = initial_best_overall

        for it in range(start_iter, args.iterations + 1):
            # Pick a historical / anchor opponent for `args.hist_prob` fraction of games
            chosen_hist_model: HexHybridNet | None = None
            hist_tag_opp = ""
            if args.hist_prob > 0.0 and hist_model_slot is not None:
                pool_files = sorted(hist_dir.glob("hist_it*.pt"))
                use_anchor_now = (
                    hist_anchor_model is not None
                    and (not pool_files or float(train_rng.random()) < 0.25)
                )
                if use_anchor_now:
                    chosen_hist_model = hist_anchor_model
                    hist_tag_opp = "Anc"
                elif pool_files:
                    pick_p = pool_files[int(train_rng.integers(0, len(pool_files)))]
                    h_ckpt = torch.load(pick_p, map_location="cpu", weights_only=False)
                    # In-place load preserves CUDA Graph tensor addresses!
                    hist_model_slot.load_state_dict(h_ckpt["model_state_dict"], strict=True)
                    hist_model_slot.eval()
                    chosen_hist_model = hist_model_slot
                    hist_tag_opp = pick_p.stem.replace("hist_", "")

            sp_stats = generate_selfplay_games(
                model=actor_model,
                device=device,
                buffer=buffer,
                n_games=args.games_per_iter,
                parallel_games=args.parallel_games,
                full_cfg=full_cfg,
                fast_cfg=fast_cfg,
                full_search_prob=args.full_search_prob,
                seed=args.seed + it * 10_000,
                hist_model=chosen_hist_model,
                hist_prob=args.hist_prob if chosen_hist_model is not None else 0.0,
                hist_cfg=hist_cfg,
                td_lambda=args.td_lambda,
            )

            shard_note = ""
            if use_shards and int(sp_stats["samples"]) > 0:
                it_rec = buffer.extract_recent(int(sp_stats["samples"]))
                it_sp = save_shard(
                    shards_dir,
                    iteration=it,
                    states=it_rec["states"],
                    policies=it_rec["policies"],
                    wdl=it_rec["wdl"],
                    hq_hp=it_rec["hq_hp"],
                    policy_mask=it_rec["policy_mask"],
                    extra_meta={"games": int(sp_stats["games"]), "draw_rate": round(sp_stats["draw_rate"], 4)},
                    short_term_v=it_rec["short_term_v"],
                    opp_next_act=it_rec["opp_next_act"],
                    opp_next_valid=it_rec["opp_next_valid"],
                    td_returns=it_rec["td_returns"],
                )
                shard_note = f", sh={it_sp.stat().st_size / 1e6:.1f}M"

            # Dynamic step count proportional to new samples (prevents cold-buffer overfitting)
            if args.train_steps > 0:
                eff_steps = args.train_steps
            else:
                new_samples = max(1, int(sp_stats["samples"]))
                eff_steps = int(round((new_samples * args.replay_ratio) / args.batch_size))
                eff_steps = max(40, min(200, eff_steps))

            if wu_iters > 0 and it <= wu_iters:
                wu_lr = args.lr * (0.2 + 0.8 * (float(it) / float(wu_iters)))
                for pg in optimizer.param_groups:
                    pg["lr"] = wu_lr
            cur_lr = optimizer.param_groups[0]["lr"]
            t_tr = time.perf_counter()
            tr_stats = train_on_buffer(
                model=model,
                optimizer=optimizer,
                buffer=buffer,
                device=device,
                steps=eff_steps,
                batch_size=args.batch_size,
                rng=train_rng,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                scaler=scaler,
                use_c6_aug=not args.no_c6_aug,
                recency_power=args.recency_power,
                value_weight=args.value_weight,
                wdl_label_smoothing=args.wdl_label_smoothing,
                wdl_q_ratio=args.wdl_q_ratio,
                battle_aux_weight=args.battle_aux_weight,
                st_val_weight=args.st_val_weight,
                opp_aux_weight=args.opp_aux_weight,
            )
            if wu_iters == 0 or it >= wu_iters:
                scheduler.step()
            tr_sec = time.perf_counter() - t_tr

            # Continuous EMA update into CUDA-Graph-backed actor_model (zero stall!)
            _update_ema_inplace(actor_model, model, decay=args.ema_decay)
            actor_model.eval()

            # Periodically snapshot EMA actor weights into rolling hist_pool/
            if (
                args.hist_prob > 0.0
                and args.hist_snapshot_every > 0
                and it % args.hist_snapshot_every == 0
            ):
                snap_p = hist_dir / f"hist_it{it:04d}.pt"
                tmp_hp = hist_dir / f".hist_it{it:04d}.tmp.pt"
                torch.save(
                    {"model_state_dict": {k: v.detach().cpu() for k, v in actor_model.state_dict().items()}},
                    tmp_hp,
                )
                tmp_hp.replace(snap_p)
                all_snaps = sorted(hist_dir.glob("hist_it*.pt"))
                while len(all_snaps) > max(1, int(args.hist_pool_size)):
                    oldest = all_snaps.pop(0)
                    try:
                        oldest.unlink(missing_ok=True)
                    except OSError:
                        pass

            torch.save(
                {
                    "model_state_dict": actor_model.state_dict(),
                    "raw_model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "engine_meta": engine_metadata(),
                    "iteration": it,
                },
                run_dir / "latest.pt",
            )

            vs_heur = vs_s2 = vs_s3 = vs_best = float("nan")
            osr_s2 = osr_s3 = osr_best = z_best = float("nan")
            selo_s2 = selo_s3 = selo_best = float("nan")
            promoted = False
            champion = False
            eval_queued_tag = ""
            if it % args.eval_every == 0 or it == args.iterations:
                if async_eval is not None:
                    cand_snap = run_dir / f".eval_cand_it{it:04d}.pt"
                    tmp_snap = run_dir / f".eval_cand_it{it:04d}.tmp.pt"
                    torch.save(
                        {
                            "model_state_dict": {k: v.detach().cpu() for k, v in actor_model.state_dict().items()},
                            "model_config": model_config,
                            "engine_meta": engine_metadata(),
                            "iteration": it,
                        },
                        tmp_snap,
                    )
                    tmp_snap.replace(cand_snap)
                    async_eval.submit(it, cand_snap, is_baseline=False, delete_after=True)
                    eval_queued_tag = f" | [async_eval queued q={async_eval.queue.qsize()}]"
                else:
                    cand_bot = EndgameSolverWrapper(
                        GumbelMCTSBot(
                            actor_model,
                            device=device,
                            num_simulations=args.eval_sims,
                            max_considered_actions=min(12, args.max_considered),
                            name=f"AZ-ema{it}",
                        ),
                        name=f"AZ-ema{it}+S",
                    )
                    mid_opp = (
                        EndgameSolverWrapper(
                            GumbelMCTSBot(
                                anchor_model_sync,
                                device=device,
                                num_simulations=args.eval_sims,
                                max_considered_actions=min(12, args.max_considered),
                                name="Anchor",
                            ),
                            name="Anchor+S",
                        )
                        if anchor_model_sync is not None
                        else SearchBot(depth=2, beam_width=10)
                    )
                    r_s2 = play_match_batched(cand_bot, mid_opp, n_games=args.eval_games, seed=9500)
                    r_s3 = play_match_batched(cand_bot, SearchBot(depth=3, beam_width=8), n_games=args.eval_games, seed=9700)
                    ov_score = 0.5 * (r_s2.osr_k2 + r_s3.osr_k2)
                    vs_heur = ov_score * 100.0  # overall_k2 stored in overall slot for CSV compatibility
                    vs_s2 = r_s2.score_a * 100.0
                    vs_s3 = r_s3.score_a * 100.0
                    osr_s2 = r_s2.osr_k2 * 100.0
                    osr_s3 = r_s3.osr_k2 * 100.0
                    selo_s2 = r_s2.safe_elo_95
                    selo_s3 = r_s3.safe_elo_95

                    if not args.no_eval_best:
                        assert best_model is not None
                        best_bot = EndgameSolverWrapper(
                            GumbelMCTSBot(
                                best_model,
                                device=device,
                                num_simulations=args.eval_sims,
                                max_considered_actions=min(12, args.max_considered),
                                name="AZ-best",
                            ),
                            name="AZ-best+S",
                        )
                        r_b = play_match_batched(cand_bot, best_bot, n_games=args.eval_games, seed=9900 + it * 31)
                        vs_best = r_b.score_a * 100.0
                        osr_best = r_b.osr_k2 * 100.0
                        selo_best = r_b.safe_elo_95
                        z_best = r_b.penta_z

                    if r_s3.osr_k2 > best_s3_score:
                        best_s3_score = r_s3.osr_k2
                        torch.save(
                            {
                                "model_state_dict": actor_model.state_dict(),
                                "model_config": model_config,
                                "engine_meta": engine_metadata(),
                                "iteration": it,
                                "vs_s3": vs_s3,
                                "osr_k2_s3": osr_s3,
                                "safe_elo_s3": selo_s3,
                            },
                            run_dir / "best_vs_s3.pt",
                        )

                    if ov_score > best_overall_score:
                        best_overall_score = ov_score
                        torch.save(
                            {
                                "model_state_dict": actor_model.state_dict(),
                                "model_config": model_config,
                                "engine_meta": engine_metadata(),
                                "iteration": it,
                                "vs_mid": vs_s2,
                                "osr_k2_mid": osr_s2,
                                "safe_elo_mid": selo_s2,
                                "mid_label": mid_label,
                                "vs_s3": vs_s3,
                                "osr_k2_s3": osr_s3,
                                "safe_elo_s3": selo_s3,
                                "overall_k2": vs_heur,
                                "overall": 0.5 * (vs_s2 + vs_s3),
                            },
                            run_dir / "champion_overall.pt",
                        )
                        champion = True

                    if (not args.no_eval_best) and best_model is not None and (vs_best / 100.0) >= args.promote_threshold:
                        best_model.load_state_dict(actor_model.state_dict())
                        best_model.eval()
                        torch.save(
                            {
                                "model_state_dict": best_model.state_dict(),
                                "model_config": model_config,
                                "engine_meta": engine_metadata(),
                                "iteration": it,
                                "vs_mid": vs_s2,
                                "osr_k2_mid": osr_s2,
                                "safe_elo_mid": selo_s2,
                                "mid_label": mid_label,
                                "vs_s3": vs_s3,
                                "osr_k2_s3": osr_s3,
                                "safe_elo_s3": selo_s3,
                                "overall_k2": vs_heur,
                                "overall": 0.5 * (vs_s2 + vs_s3),
                            },
                            best_ckpt_path,
                        )
                        promoted = True

            promo_tag = (" *PROMOTED*" if promoted else "") + (" *CHAMP*" if champion else "")
            vs_best_str = (
                f" vsBest={vs_best:4.1f}%(k2={osr_best:4.1f}%,sElo={selo_best:+4.0f})"
                if not np.isnan(vs_best)
                else ""
            )
            eval_str = (
                f" | vs{mid_label}={vs_s2:4.1f}%(k2={osr_s2:4.1f}%,sElo={selo_s2:+4.0f}) "
                f"vsS3={vs_s3:4.1f}%(k2={osr_s3:4.1f}%,sElo={selo_s3:+4.0f}) overall_k2={vs_heur:4.1f}%"
                f"{vs_best_str}{promo_tag}"
                if not np.isnan(vs_s2)
                else eval_queued_tag
            )
            hist_log = ""
            if int(sp_stats.get("hist_games", 0)) > 0:
                hist_log = f", h={int(sp_stats['hist_games'])}g/{hist_tag_opp}({sp_stats['hist_actor_wr']*100:.0f}%)"
            log(
                f"[Iter {it:02d}/{args.iterations:02d}] "
                f"sp={int(sp_stats['games'])}g/{sp_stats['sec']:.1f}s ({sp_stats['games_per_min']:.0f} g/min, "
                f"win={buffer.active_window_size():,}/{buffer.total_added:,}{shard_note}, "
                f"dr={sp_stats['draw_rate']*100:.1f}%, H/B={sp_stats['heg_vs_bor_rate']*100:.0f}%{hist_log}) | "
                f"tr={eff_steps}st/{tr_sec:.1f}s lr={cur_lr:.1e} loss={tr_stats['loss']:.4f} "
                f"(pol={tr_stats['policy_loss']:.4f}, wdl={tr_stats['wdl_loss']:.4f}, hq={tr_stats['hq_loss']:.4f}, "
                f"gn={tr_stats['grad_norm']:.2f}, dW={tr_stats['rel_dw_pct']:.2f}%)"
                f"{eval_str}"
            )
            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        it,
                        int(sp_stats["games"]),
                        f"{sp_stats['sec']:.1f}",
                        f"{sp_stats['games_per_min']:.1f}",
                        buffer.size,
                        eff_steps,
                        f"{cur_lr:.6f}",
                        f"{tr_stats['loss']:.5f}",
                        f"{tr_stats['policy_loss']:.5f}",
                        f"{tr_stats['wdl_loss']:.5f}",
                        f"{tr_stats['hq_loss']:.5f}",
                        f"{sp_stats['draw_rate']*100:.2f}",
                        f"{sp_stats['heg_vs_bor_rate']*100:.2f}",
                        "" if np.isnan(vs_heur) else f"{vs_heur:.2f}",
                        "" if np.isnan(vs_s2) else f"{vs_s2:.2f}",
                        "" if np.isnan(vs_s3) else f"{vs_s3:.2f}",
                        "" if np.isnan(vs_best) else f"{vs_best:.2f}",
                    ]
                )

            if (args.save_state_every > 0 and it % args.save_state_every == 0) or it == args.iterations:
                cur_best_s3 = async_eval.get_best_s3_score() if async_eval is not None else best_s3_score
                cur_best_ov = async_eval.get_best_overall_score() if async_eval is not None else best_overall_score
                manifest_p = _save_training_checkpoint(
                    run_dir=run_dir,
                    iteration=it,
                    total_iterations=args.iterations,
                    model=model,
                    actor_model=actor_model,
                    best_model=best_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    buffer=buffer,
                    train_rng=train_rng,
                    model_config=model_config,
                    best_s3_score=cur_best_s3,
                    best_overall_score=cur_best_ov,
                    keep_snapshot=(it % max(10, args.save_state_every * 2) == 0 or it == args.iterations),
                    use_shards=use_shards,
                    best_ckpt_path=best_ckpt_path,
                )
                log(
                    f"  [ckpt] Saved resumable training state -> {manifest_p.name} "
                    f"(iter={it}, win={buffer.active_window_size():,}, total={buffer.total_added:,})"
                )
    finally:
        if async_eval is not None:
            log("[AsyncEval] Waiting for remaining evaluation(s) to finish cleanly...")
            async_eval.flush_and_close(drain_all=bool(args.eval_drain_all))
            log("[AsyncEval] Worker shut down cleanly.")
        log_f.close()


if __name__ == "__main__":
    main()
