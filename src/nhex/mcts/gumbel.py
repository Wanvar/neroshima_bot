"""
nhex.mcts.gumbel: Adaptive Batched Parallel Gumbel AlphaZero MCTS.

Balances single-tree critical-path latency AND multi-game GPU throughput:
  * In a Sequential Halving phase with `cur_m` active root candidates, all `cur_m`
    candidates descend strictly disjoint root subtrees -> up to `cur_m` leaves
    per tree can be expanded simultaneously in one wave with ZERO collisions and
    ZERO staleness!
  * `target_eval_batch` automatically chooses `leaves_per_tree = max(1, target // active_trees)`:
      - Single-game play (`B=1`): sends all `cur_m` candidates in 1 GPU batch per
        phase (~5-6 GPU calls instead of 25 -> 5-7x faster, or ~30x with CUDA Graphs!).
      - Parallel self-play (`B=64`): sends 1 leaf per tree (`batch=64`) with full
        GPU utilization, seamlessly ramping intra-tree batching as tail games finish.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .. import defs
from ..encode import full as encode_full
from ..engine import rules
from ..engine.state import randomize_both_undrawn as _randomize_both_undrawn
from ..models.hex_hybrid_net import HexHybridNet


@dataclass
class GumbelConfig:
    num_simulations: int = 32
    max_considered_actions: int = 16
    c_visit: float = 50.0
    c_scale: float = 0.25   # scaled for Q in [-1, 1] (balances sigma(Q) vs prior_logits)
    score_weight: float = 0.05
    add_gumbel_noise: bool = True
    gumbel_scale: float = 1.0
    gumbel_late_scale: float = 1.0
    gumbel_final_scale: float = 0.05
    gumbel_late_turn: int = 12
    randomize_undrawn: bool = True
    target_eval_batch: int = 64
    # Expecti-MCTS (Chance Nodes + Progressive Widening + Common Random Numbers)
    use_chance_nodes: bool = False
    pw_c: float = 1.2
    pw_alpha: float = 0.55
    use_crn: bool = True


class _ChanceNode:
    """
    Stochastic draw node created at turn transitions / Mulligans where
    `0 < k_drawn < undrawn_before`. Uses Progressive Widening, Common Random
    Numbers (CRN) shared across sibling chance nodes at the same turn depth,
    and sorted-hand deduplication with frequency-proportional visit balancing.
    """
    __slots__ = (
        "parent_state",
        "action",
        "parent_player",
        "draw_player",
        "turn_key",
        "visit_count",
        "value_sum",
        "samples_tried",
        "outcomes",
        "outcome_weights",
        "outcome_visits",
        "outcome_by_key",
    )

    def __init__(
        self,
        parent_state: np.ndarray,
        action: np.ndarray,
        parent_player: int,
        draw_player: int,
        turn_key: tuple[int, int, int],
    ):
        self.parent_state = parent_state
        self.action = action
        self.parent_player = parent_player
        self.draw_player = draw_player
        self.turn_key = turn_key
        self.visit_count = 0
        self.value_sum = 0.0
        self.samples_tried = 0
        self.outcomes: list[_Node] = []
        self.outcome_weights: list[int] = []
        self.outcome_visits: list[int] = []
        self.outcome_by_key: dict[tuple[int, ...], int] = {}


def _hand_multiset_key(state: np.ndarray, player: int) -> tuple[int, ...]:
    p_idx = player - 1
    off = defs.PILES_OFF + p_idx * defs.PILE_LEN
    ptr = int(state[defs.PILE_PTR_OFF + p_idx])
    hl = int(state[defs.HAND_LEN_OFF + p_idx])
    return tuple(sorted(int(state[off + ptr + i]) for i in range(hl)))


def _stochastic_draw_info(
    parent_state: np.ndarray,
    action: np.ndarray,
    child_state: np.ndarray,
) -> tuple[bool, int, tuple[int, int, int]]:
    """
    Detect whether `parent_state --action--> child_state` performed a genuinely
    random draw (`0 < k_drawn < undrawn_before`).
    Returns `(is_stochastic, draw_player, turn_key)`.
    """
    if child_state[defs.META_DONE] != 0:
        return False, 0, (0, 0, 0)

    is_mull = (
        int(parent_state[defs.META_STAGE]) == defs.STAGE_MULLIGAN
        and int(action[defs.ACT_KIND]) == defs.ACT_DISCARD
    )
    turn_changed = int(child_state[defs.META_TURN]) != int(parent_state[defs.META_TURN])

    if is_mull:
        dp = int(parent_state[defs.META_PLAYER])
        p_idx = dp - 1
        old_undrawn = defs.PILE_LEN - int(parent_state[defs.PILE_PTR_OFF + p_idx]) - int(parent_state[defs.HAND_LEN_OFF + p_idx])
        k_drawn = int(child_state[defs.HAND_LEN_OFF + p_idx])
        if 0 < k_drawn < old_undrawn:
            return True, dp, (int(child_state[defs.META_TURN]), dp, 1)
        return False, 0, (0, 0, 0)

    if turn_changed:
        dp = int(child_state[defs.META_PLAYER])
        p_idx = dp - 1
        old_hl = int(parent_state[defs.HAND_LEN_OFF + p_idx])
        old_ptr = int(parent_state[defs.PILE_PTR_OFF + p_idx])
        old_undrawn = defs.PILE_LEN - old_ptr - old_hl
        k_drawn = int(child_state[defs.HAND_LEN_OFF + p_idx]) - old_hl
        if 0 < k_drawn < old_undrawn:
            return True, dp, (int(child_state[defs.META_TURN]), dp, 0)

    return False, 0, (0, 0, 0)


def _get_crn_seed(
    crn_table: dict[tuple[int, int, int, int], int],
    turn_key: tuple[int, int, int],
    sample_idx: int,
    rng: np.random.Generator,
    use_crn: bool,
) -> int:
    if not use_crn:
        return int(rng.integers(1, 2**31 - 1))
    full_key = (turn_key[0], turn_key[1], turn_key[2], sample_idx)
    sd = crn_table.get(full_key)
    if sd is None:
        sd = int(rng.integers(1, 2**31 - 1))
        crn_table[full_key] = sd
    return sd


def _sample_chance_outcome(
    cnode: _ChanceNode,
    crn_table: dict[tuple[int, int, int, int], int],
    rng: np.random.Generator,
    cfg: GumbelConfig,
    alive_buf: np.ndarray,
    prebattle: np.ndarray,
    dummy_log: np.ndarray,
) -> tuple[_Node, int]:
    """
    Either widen `cnode` with a new CRN draw sample (deduplicated by sorted hand)
    or select the least-visited existing outcome proportional to empirical weight.
    """
    next_n = cnode.visit_count + 1
    target_k = max(1, int(cfg.pw_c * (next_n ** cfg.pw_alpha)))

    if cnode.samples_tried < target_k or not cnode.outcomes:
        j = cnode.samples_tried
        cnode.samples_tried = j + 1
        seed = _get_crn_seed(crn_table, cnode.turn_key, j, rng, cfg.use_crn)

        tmp = cnode.parent_state.copy()
        _randomize_both_undrawn(tmp, seed)
        out_state = np.empty(defs.STATE_LEN, dtype=np.int8)
        rules.apply_action(tmp, cnode.action, out_state, alive_buf, prebattle, dummy_log)

        hkey = _hand_multiset_key(out_state, cnode.draw_player)
        existing = cnode.outcome_by_key.get(hkey)
        if existing is not None:
            cnode.outcome_weights[existing] += 1
            return cnode.outcomes[existing], existing

        out_idx = len(cnode.outcomes)
        child_node = _Node(out_state, cfg.score_weight)
        cnode.outcomes.append(child_node)
        cnode.outcome_weights.append(1)
        cnode.outcome_visits.append(0)
        cnode.outcome_by_key[hkey] = out_idx
        return child_node, out_idx

    # Select existing outcome with minimum (visits / weight) for unbiased expectation!
    best_i = 0
    best_ratio = cnode.outcome_visits[0] / cnode.outcome_weights[0]
    for i in range(1, len(cnode.outcomes)):
        r = cnode.outcome_visits[i] / cnode.outcome_weights[i]
        if r < best_ratio:
            best_ratio = r
            best_i = i
    return cnode.outcomes[best_i], best_i


class _Node:
    __slots__ = (
        "state",
        "player",
        "terminal",
        "terminal_value",
        "expanded",
        "visit_count",
        "value_sum",
        "raw_value",
        "legal_actions",
        "legal_indices",
        "prior_logits",
        "prior_probs",
        "children",
        "child_visits",
        "child_value_sum",
    )

    def __init__(self, state: np.ndarray, score_weight: float):
        self.state = state
        self.player = int(state[defs.META_PLAYER])
        self.terminal = bool(state[defs.META_DONE] != 0)
        self.terminal_value = _terminal_value(state, self.player, score_weight) if self.terminal else 0.0
        self.expanded = False
        self.visit_count = 0
        self.value_sum = 0.0
        self.raw_value = self.terminal_value
        self.legal_actions: np.ndarray | None = None
        self.legal_indices: np.ndarray | None = None
        self.prior_logits: np.ndarray | None = None
        self.prior_probs: np.ndarray | None = None
        self.children: list[_Node | None] = []
        self.child_visits: np.ndarray | None = None
        self.child_value_sum: np.ndarray | None = None

    def q_value(self) -> float:
        if self.visit_count == 0:
            return self.raw_value
        return self.value_sum / self.visit_count


def _terminal_value(state: np.ndarray, perspective_player: int, score_weight: float) -> float:
    opp = 3 - perspective_player
    w = int(state[defs.META_WINNER])
    if w == perspective_player:
        v = 1.0
    elif w == defs.WINNER_DRAW:
        v = 0.0
    else:
        v = -1.0
    if score_weight > 0.0:
        hp_diff = (rules.hq_hp(state, perspective_player) - rules.hq_hp(state, opp)) / 20.0
        v += score_weight * max(-1.0, min(1.0, float(hp_diff)))
    return v


def _softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    s = float(np.sum(e))
    return e / s if s > 0.0 else np.full_like(x, 1.0 / len(x))


def _sigma_transform(q: np.ndarray, max_visit: int, c_visit: float, c_scale: float) -> np.ndarray:
    return (c_visit + float(max_visit)) * c_scale * q


def _completed_q_values(node: _Node) -> np.ndarray:
    visits = node.child_visits
    val_sum = node.child_value_sum
    probs = node.prior_probs
    visited = visits > 0

    q = np.empty_like(probs, dtype=np.float64)
    if np.any(visited):
        q_visited = val_sum[visited] / visits[visited]
        sum_n = float(np.sum(visits))
        prob_visited_sum = float(np.sum(probs[visited]))
        if prob_visited_sum > 1e-8:
            weighted_q = float(np.sum(probs[visited] * q_visited)) / prob_visited_sum
        else:
            weighted_q = float(np.mean(q_visited))
        v_mix = (node.raw_value + sum_n * weighted_q) / (1.0 + sum_n)
        q[:] = v_mix
        q[visited] = q_visited
    else:
        q[:] = node.raw_value
    return q


def _select_non_root_action(node: _Node, c_visit: float, c_scale: float) -> int:
    q = _completed_q_values(node)
    max_n = int(np.max(node.child_visits))
    improved_logits = node.prior_logits + _sigma_transform(q, max_n, c_visit, c_scale)
    improved_pi = _softmax(improved_logits)
    total_n = float(np.sum(node.child_visits))
    scores = improved_pi - (node.child_visits / (1.0 + total_n))
    return int(np.argmax(scores))


def _sequential_halving_schedule(num_simulations: int, m: int) -> list[tuple[int, int]]:
    if m <= 1 or num_simulations <= 0:
        return [(max(1, m), max(0, num_simulations))]

    num_phases = max(1, int(math.ceil(math.log2(m))))
    schedule: list[tuple[int, int]] = []
    remaining_sims = num_simulations
    cur_m = m

    for phase_idx in range(num_phases):
        phases_left = num_phases - phase_idx
        if cur_m <= 1 or remaining_sims <= 0:
            break
        visits = max(1, remaining_sims // (phases_left * cur_m))
        if cur_m * visits > remaining_sims:
            visits = max(1, remaining_sims // cur_m)
        if visits == 0:
            break
        schedule.append((cur_m, visits))
        remaining_sims -= cur_m * visits
        cur_m = max(1, cur_m // 2)

    if remaining_sims > 0 and schedule:
        last_m, last_v = schedule[-1]
        extra_v = remaining_sims // last_m
        if extra_v > 0:
            schedule[-1] = (last_m, last_v + extra_v)
            remaining_sims -= extra_v * last_m
        if remaining_sims > 0:
            schedule.append((min(last_m, remaining_sims), 1))

    return schedule


def _expand_nodes_with_net(
    nodes: list[_Node],
    model: HexHybridNet,
    device: torch.device,
    score_weight: float,
    actions_buf: np.ndarray,
) -> None:
    if not nodes:
        return
    states_np = np.stack([nd.state for nd in nodes], axis=0)
    policy_logits, values = model.infer_mcts(
        states_np, device=device, use_amp=True, score_weight=score_weight
    )

    for i, nd in enumerate(nodes):
        n_act = int(rules.legal_actions(nd.state, actions_buf))
        if n_act <= 0:
            nd.terminal = True
            nd.expanded = True
            nd.raw_value = 0.0
            continue

        acts = actions_buf[:n_act].copy()
        idxs = np.empty(n_act, dtype=np.int32)
        for k in range(n_act):
            idxs[k] = encode_full.action_to_policy_idx(acts[k])

        logits = policy_logits[i, idxs].astype(np.float64)
        logits = logits - float(np.max(logits))

        nd.legal_actions = acts
        nd.legal_indices = idxs
        nd.prior_logits = logits
        nd.prior_probs = _softmax(logits)
        nd.raw_value = float(values[i])
        nd.children = [None] * n_act
        nd.child_visits = np.zeros(n_act, dtype=np.int32)
        nd.child_value_sum = np.zeros(n_act, dtype=np.float64)
        nd.expanded = True


def _backup_path(
    path: list[tuple[_Node | _ChanceNode, int]],
    leaf_value: float,
    leaf_player: int,
) -> None:
    val = leaf_value
    val_player = leaf_player
    for node, idx in reversed(path):
        if isinstance(node, _ChanceNode):
            if node.parent_player != val_player:
                val = -val
                val_player = node.parent_player
            node.visit_count += 1
            node.value_sum += val
            node.outcome_visits[idx] += 1
            continue
        if node.player != val_player:
            val = -val
            val_player = node.player
        node.visit_count += 1
        node.value_sum += val
        node.child_visits[idx] += 1
        node.child_value_sum[idx] += val


def gumbel_search_batch(
    states: np.ndarray,
    model: HexHybridNet,
    device: torch.device,
    rng: np.random.Generator,
    cfg: GumbelConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run adaptive batched Gumbel AlphaZero MCTS over `B` root states (`int8[B, STATE_LEN]`).

    Returns:
      * chosen_actions   : int8[B, ACTION_LEN]
      * improved_policy  : float32[B, POLICY_SIZE]
      * root_values      : float32[B]
    """
    cfg = cfg or GumbelConfig()
    states_arr = np.asarray(states, dtype=np.int8)
    if states_arr.ndim == 1:
        states_arr = states_arr[None, :]
    bsz = states_arr.shape[0]

    actions_buf = np.empty((defs.MAX_LEGAL_ACTIONS, defs.ACTION_LEN), dtype=np.int8)
    alive_buf = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    roots: list[_Node] = []
    crn_tables: list[dict[tuple[int, int, int, int], int]] = [{} for _ in range(bsz)]
    for b in range(bsz):
        s_copy = states_arr[b].copy()
        if cfg.randomize_undrawn and s_copy[defs.META_DONE] == 0:
            _randomize_both_undrawn(s_copy, int(rng.integers(1, 2**31 - 1)))
        roots.append(_Node(s_copy, cfg.score_weight))

    to_expand = [r for r in roots if not r.terminal]
    _expand_nodes_with_net(to_expand, model, device, cfg.score_weight, actions_buf)

    gumbels: list[np.ndarray | None] = [None] * bsz
    candidates: list[np.ndarray | None] = [None] * bsz
    schedules: list[list[tuple[int, int]]] = [[] for _ in range(bsz)]
    phase_idx = [0] * bsz
    phase_step = [0] * bsz
    active_trees: list[int] = []

    for b, r in enumerate(roots):
        if r.terminal or r.legal_actions is None or len(r.legal_actions) == 0:
            continue
        n_act = len(r.legal_actions)
        if cfg.add_gumbel_noise:
            phase_b = int(r.state[defs.META_PHASE])
            stage_b = int(r.state[defs.META_STAGE])
            turn_b = int(r.state[defs.META_TURN])
            if (
                phase_b == defs.PHASE_FINAL
                or phase_b == defs.PHASE_OVERTIME
                or stage_b == defs.STAGE_MEDIC_PICK
                or stage_b == defs.STAGE_MEDIC_TARGET
                or stage_b == defs.STAGE_QM_CHOICE
                or stage_b == defs.STAGE_CLOWN_CHOICE
            ):
                g_scale = cfg.gumbel_final_scale
            elif turn_b >= cfg.gumbel_late_turn:
                g_scale = cfg.gumbel_late_scale
            else:
                g_scale = cfg.gumbel_scale
            g = rng.gumbel(loc=0.0, scale=1.0, size=n_act) * g_scale
        else:
            g = np.zeros(n_act, dtype=np.float64)
        gumbels[b] = g

        if n_act == 1 or cfg.num_simulations <= 0:
            candidates[b] = np.array([0], dtype=np.int32)
            continue

        m = min(cfg.max_considered_actions, n_act)
        top_scores = g + r.prior_logits
        top_m = np.argpartition(top_scores, -m)[-m:]
        top_m = top_m[np.argsort(top_scores[top_m])[::-1]].astype(np.int32)
        candidates[b] = top_m
        schedules[b] = _sequential_halving_schedule(cfg.num_simulations, m)
        if schedules[b]:
            active_trees.append(b)

    # Adaptive wave loop:
    # Each active tree pulls up to `min(leaves_per_tree, cur_m, remaining_in_phase)`
    # DISTINCT root candidates in one GPU batch -> zero collisions, zero staleness!
    while active_trees:
        leaves_per_tree = max(1, cfg.target_eval_batch // len(active_trees))
        pending_leaves: list[_Node] = []
        pending_paths: list[list[tuple[_Node, int]]] = []
        next_active: list[int] = []

        for b in active_trees:
            r = roots[b]
            sched = schedules[b]
            p_i = phase_idx[b]
            cur_m, visits_per_cand = sched[p_i]
            cand_arr = candidates[b]

            phase_total = cur_m * visits_per_cand
            rem_in_phase = phase_total - phase_step[b]
            # At most `cur_m` distinct root candidates per wave -> disjoint subtrees!
            wave_k = min(leaves_per_tree, cur_m, rem_in_phase)

            for _ in range(wave_k):
                cand_slot = phase_step[b] % cur_m
                root_act_idx = int(cand_arr[cand_slot])
                phase_step[b] += 1

                path: list[tuple[_Node | _ChanceNode, int]] = []
                node = r
                act_idx = root_act_idx
                crn_b = crn_tables[b]

                while True:
                    path.append((node, act_idx))
                    child = node.children[act_idx]
                    if child is None:
                        child_state = np.empty(defs.STATE_LEN, dtype=np.int8)
                        rules.apply_action(
                            node.state,
                            node.legal_actions[act_idx],
                            child_state,
                            alive_buf,
                            prebattle,
                            dummy_log,
                        )
                        if cfg.use_chance_nodes:
                            is_stoch, dp, tkey = _stochastic_draw_info(
                                node.state, node.legal_actions[act_idx], child_state
                            )
                            if is_stoch:
                                cnode = _ChanceNode(
                                    node.state,
                                    node.legal_actions[act_idx],
                                    node.player,
                                    dp,
                                    tkey,
                                )
                                node.children[act_idx] = cnode
                                child = cnode
                            else:
                                child = _Node(child_state, cfg.score_weight)
                                node.children[act_idx] = child
                        else:
                            child = _Node(child_state, cfg.score_weight)
                            node.children[act_idx] = child

                    if isinstance(child, _ChanceNode):
                        out_node, out_idx = _sample_chance_outcome(
                            child, crn_b, rng, cfg, alive_buf, prebattle, dummy_log
                        )
                        path.append((child, out_idx))
                        child = out_node

                    if child.terminal:
                        _backup_path(path, child.terminal_value, child.player)
                        break

                    if not child.expanded:
                        pending_leaves.append(child)
                        pending_paths.append(path)
                        break

                    node = child
                    act_idx = _select_non_root_action(node, cfg.c_visit, cfg.c_scale)

            if phase_step[b] >= phase_total:
                phase_idx[b] += 1
                phase_step[b] = 0
                if phase_idx[b] < len(sched):
                    next_active.append(b)
            else:
                next_active.append(b)

        if pending_leaves:
            _expand_nodes_with_net(pending_leaves, model, device, cfg.score_weight, actions_buf)
            for leaf, path in zip(pending_leaves, pending_paths):
                _backup_path(path, leaf.raw_value, leaf.player)

        for b in next_active:
            if phase_step[b] == 0 and phase_idx[b] > 0:
                r = roots[b]
                cur_m, _ = schedules[b][phase_idx[b]]
                cand_arr = candidates[b]
                q = _completed_q_values(r)
                max_n = int(np.max(r.child_visits))
                sig = _sigma_transform(q, max_n, cfg.c_visit, cfg.c_scale)
                cand_scores = gumbels[b][cand_arr] + r.prior_logits[cand_arr] + sig[cand_arr]
                keep = np.argsort(cand_scores)[::-1][:cur_m]
                candidates[b] = cand_arr[keep]

        active_trees = next_active

    chosen_actions = np.full((bsz, defs.ACTION_LEN), defs.ACT_NONE, dtype=np.int8)
    improved_policy = np.zeros((bsz, encode_full.POLICY_SIZE), dtype=np.float32)
    root_values = np.zeros(bsz, dtype=np.float32)

    for b, r in enumerate(roots):
        if r.terminal or r.legal_actions is None or len(r.legal_actions) == 0:
            root_values[b] = float(r.terminal_value)
            continue

        q = _completed_q_values(r)
        max_n = int(np.max(r.child_visits))
        sig = _sigma_transform(q, max_n, cfg.c_visit, cfg.c_scale)
        improved_logits = r.prior_logits + sig
        improved_pi = _softmax(improved_logits)

        improved_policy[b, r.legal_indices] = improved_pi.astype(np.float32)
        root_values[b] = float(np.sum(improved_pi * q))

        cand_arr = candidates[b]
        if cand_arr is not None and len(cand_arr) > 0:
            final_scores = gumbels[b][cand_arr] + r.prior_logits[cand_arr] + sig[cand_arr]
            best_local = int(cand_arr[int(np.argmax(final_scores))])
        else:
            best_local = int(np.argmax(improved_pi))
        chosen_actions[b] = r.legal_actions[best_local]

    return chosen_actions, improved_policy, root_values
