"""
nhex.bots.arena: reusable match & round-robin tournament runner for baseline bots
and future neural / MCTS checkpoints.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import numpy as np

from .. import defs
from ..engine import rules, state as est
from .base import Bot
from .heuristic_bot import HeuristicBot, SearchBot, _randomize_both_undrawn
from .random_bot import RandomBot


def mask_hidden_state(state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Return a fair observation copy of `state` where both players' undrawn piles
    are randomly permuted (preserving exact remaining multisets, hiding order).
    Ensures no bot can ever peek at true future draws even if it forgets to shuffle.
    """
    obs = state.copy()
    if obs[defs.META_DONE] == 0:
        _randomize_both_undrawn(obs, int(rng.integers(1, 2**31 - 1)))
    return obs


def mask_hidden_states_batch(states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Batch version of `mask_hidden_state` for `int8[B, STATE_LEN]`."""
    obs = states.copy()
    seeds = rng.integers(1, 2**31 - 1, size=obs.shape[0])
    for i in range(obs.shape[0]):
        if obs[i, defs.META_DONE] == 0:
            _randomize_both_undrawn(obs[i], int(seeds[i]))
    return obs


def _pentanomial_counts(game_scores: list[float]) -> tuple[int, int, int, int, int]:
    """
    Aggregate paired game scores for bot A (1.0=W, 0.5=D, 0.0=L) into
    Pentanomial counts `(WW, WD, tie, DL, LL)` over pairs `(2k, 2k+1)`.
    """
    ww = wd = tie = dl = ll = 0
    n_pairs = len(game_scores) // 2
    for k in range(n_pairs):
        ps = game_scores[2 * k] + game_scores[2 * k + 1]
        if ps >= 1.75:
            ww += 1
        elif ps >= 1.25:
            wd += 1
        elif ps >= 0.75:
            tie += 1
        elif ps >= 0.25:
            dl += 1
        else:
            ll += 1
    return ww, wd, tie, dl, ll


@dataclass
class MatchResult:
    bot_a: str
    bot_b: str
    games: int
    wins_a: int
    draws: int
    wins_b: int
    avg_hp_a: float
    avg_hp_b: float
    avg_turns: float
    ms_per_move_a: float
    ms_per_move_b: float
    penta_ww: int = 0
    penta_wd: int = 0
    penta_tie: int = 0
    penta_dl: int = 0
    penta_ll: int = 0

    @property
    def score_a(self) -> float:
        return (self.wins_a + 0.5 * self.draws) / max(1, self.games)

    @property
    def n_pairs(self) -> int:
        return self.penta_ww + self.penta_wd + self.penta_tie + self.penta_dl + self.penta_ll

    @property
    def decisive_pairs(self) -> int:
        return self.penta_ww + self.penta_wd + self.penta_dl + self.penta_ll

    @property
    def outsmart_ratio(self) -> float:
        """Raw fraction of decisive seat-swapped pairs (2:0 or 1.5:0.5 vs 0.5:1.5 or 0:2) won by bot A."""
        dec = self.decisive_pairs
        return (self.penta_ww + self.penta_wd) / dec if dec > 0 else 0.5

    def osr_smooth(self, k: float = 2.0) -> float:
        """Laplace-smoothed Outsmart Ratio `(pair_wins + k) / (decisive_pairs + 2k)` (default k=2)."""
        return (self.penta_ww + self.penta_wd + k) / (self.decisive_pairs + 2.0 * k)

    @property
    def osr_k2(self) -> float:
        """Primary ranking metric: Laplace-smoothed Outsmart Ratio with prior k=2."""
        return self.osr_smooth(2.0)

    @property
    def pentanomial(self) -> tuple[int, int, int, int, int]:
        return (self.penta_ww, self.penta_wd, self.penta_tie, self.penta_dl, self.penta_ll)

    @property
    def penta_mean(self) -> float:
        n = self.n_pairs
        if n <= 0:
            return self.score_a
        return (
            1.0 * self.penta_ww
            + 0.75 * self.penta_wd
            + 0.5 * self.penta_tie
            + 0.25 * self.penta_dl
        ) / n

    @property
    def penta_se(self) -> float:
        """Bessel-corrected Pentanomial standard error of the mean pair score in [0, 1]."""
        n = self.n_pairs
        if n <= 1:
            return 0.0
        mean = self.penta_mean
        ss = (
            self.penta_ww * (1.0 - mean) ** 2
            + self.penta_wd * (0.75 - mean) ** 2
            + self.penta_tie * (0.5 - mean) ** 2
            + self.penta_dl * (0.25 - mean) ** 2
            + self.penta_ll * (0.0 - mean) ** 2
        )
        var = ss / (n - 1)
        if var <= 0.0:
            if abs(mean - 0.5) <= 1e-12:
                return 0.0
            # Zero sample variance on a 100% sweep (e.g. [5,0,0,0,0]): conservative H0 binomial SE
            return math.sqrt(0.25 / n)
        return math.sqrt(var / n)

    @property
    def penta_z(self) -> float:
        """Pentanomial Z-score testing H0: E[pair_score] = 0.5 over normalized pair scores in {0, 0.25, 0.5, 0.75, 1}."""
        se = self.penta_se
        return (self.penta_mean - 0.5) / se if se > 1e-12 else 0.0

    @property
    def los(self) -> float:
        """Likelihood of Superiority Phi(Z) in [0, 1] from Pentanomial Z-score."""
        return 0.5 * (1.0 + math.erf(self.penta_z / math.sqrt(2.0)))

    def safe_elo(self, z: float = 1.645) -> float:
        """
        One-sided lower confidence bound on Elo from Pentanomial WR & SE (default z=1.645 ~= 95% CI).
        Reads as: 'bot A is at least this many Elo stronger than bot B (95% confidence)'.
        """
        wr = self.penta_mean
        se = self.penta_se
        low = min(0.999, max(0.001, wr - z * se))
        return 400.0 * math.log10(low / (1.0 - low))

    @property
    def safe_elo_95(self) -> float:
        return self.safe_elo(1.645)

    def summary(self) -> str:
        penta_str = ""
        if self.n_pairs > 0:
            pw = self.penta_ww + self.penta_wd
            penta_str = (
                f"OSR_k2: {self.osr_k2 * 100:5.1f}% (raw {self.outsmart_ratio * 100:5.1f}%, {pw}/{self.decisive_pairs}) | "
                f"safeElo: {self.safe_elo_95:+6.1f} (LOS {self.los * 100:5.1f}%) "
                f"Penta=[{self.penta_ww},{self.penta_wd},{self.penta_tie},{self.penta_dl},{self.penta_ll}] | "
            )
        return (
            f"{self.bot_a:20s} vs {self.bot_b:20s} | "
            f"W/D/L: {self.wins_a:3d}/{self.draws:2d}/{self.wins_b:3d} "
            f"({self.score_a * 100:5.1f}%) | "
            f"{penta_str}"
            f"HQ HP: {self.avg_hp_a:4.1f} vs {self.avg_hp_b:4.1f} | "
            f"turns: {self.avg_turns:4.1f} | "
            f"ms/move: {self.ms_per_move_a:5.2f} / {self.ms_per_move_b:5.2f}"
        )


def play_game(
    bot_p1: Bot,
    bot_p2: Bot,
    game_seed: int,
    rng: np.random.Generator,
    validate: bool = False,
) -> tuple[int, int, int, int, float, float, int, int]:
    """
    Play one complete game with `bot_p1` as OWNER_P1 and `bot_p2` as OWNER_P2.
    Returns `(winner, hp1, hp2, turns, time_p1_s, time_p2_s, moves_p1, moves_p2)`.
    """
    bot_p1.reset()
    bot_p2.reset()

    state = np.zeros(defs.STATE_LEN, dtype=np.int8)
    est.new_game(state, game_seed)

    alive = np.zeros(defs.N_CELLS, dtype=np.int8)
    prebattle = np.zeros((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    time_p1 = 0.0
    time_p2 = 0.0
    moves_p1 = 0
    moves_p2 = 0

    for _ in range(900):
        if state[defs.META_DONE] != 0:
            break
        cur = int(state[defs.META_PLAYER])
        obs = mask_hidden_state(state, rng)
        t0 = time.perf_counter()
        if cur == defs.OWNER_P1:
            act = bot_p1.select_action(obs, rng)
            time_p1 += time.perf_counter() - t0
            moves_p1 += 1
        else:
            act = bot_p2.select_action(obs, rng)
            time_p2 += time.perf_counter() - t0
            moves_p2 += 1

        if validate:
            code = int(rules.check_action(state, act))
            if code != rules.ERR_OK:
                who = bot_p1.name if cur == defs.OWNER_P1 else bot_p2.name
                raise ValueError(f"{who} emitted illegal action {act.tolist()}: {rules.ERRORS[code]}")

        rules.step_action(state, act, alive, prebattle, dummy_log, 0)

    if state[defs.META_DONE] == 0:
        raise RuntimeError(f"Game (seed={game_seed}) did not terminate within 500 actions")

    winner = int(state[defs.META_WINNER])
    hp1 = int(rules.hq_hp(state, defs.OWNER_P1))
    hp2 = int(rules.hq_hp(state, defs.OWNER_P2))
    turns = int(state[defs.META_TURN])
    return winner, hp1, hp2, turns, time_p1, time_p2, moves_p1, moves_p2


def play_match(
    bot_a: Bot,
    bot_b: Bot,
    n_games: int = 40,
    seed: int = 1000,
    validate: bool = False,
) -> MatchResult:
    """
    Play `n_games` with paired seat swaps (each game seed is played twice:
    once with A as P1 and once with A as P2) to cancel first-player & deck luck.
    """
    rng = np.random.default_rng(seed)
    wins_a = 0
    draws = 0
    wins_b = 0
    sum_hp_a = 0
    sum_hp_b = 0
    sum_turns = 0
    time_a = 0.0
    time_b = 0.0
    moves_a = 0
    moves_b = 0
    game_scores: list[float] = []

    for g in range(n_games):
        pair_seed = seed + (g // 2) * 17 + 1
        a_is_p1 = (g % 2 == 0)
        if a_is_p1:
            w, hp1, hp2, turns, t1, t2, m1, m2 = play_game(bot_a, bot_b, pair_seed, rng, validate=validate)
            hp_a, hp_b = hp1, hp2
            time_a += t1
            time_b += t2
            moves_a += m1
            moves_b += m2
            if w == defs.OWNER_P1:
                wins_a += 1
                game_scores.append(1.0)
            elif w == defs.OWNER_P2:
                wins_b += 1
                game_scores.append(0.0)
            else:
                draws += 1
                game_scores.append(0.5)
        else:
            w, hp1, hp2, turns, t1, t2, m1, m2 = play_game(bot_b, bot_a, pair_seed, rng, validate=validate)
            hp_a, hp_b = hp2, hp1
            time_a += t2
            time_b += t1
            moves_a += m2
            moves_b += m1
            if w == defs.OWNER_P2:
                wins_a += 1
                game_scores.append(1.0)
            elif w == defs.OWNER_P1:
                wins_b += 1
                game_scores.append(0.0)
            else:
                draws += 1
                game_scores.append(0.5)

        sum_hp_a += hp_a
        sum_hp_b += hp_b
        sum_turns += turns

    ww, wd, tie, dl, ll = _pentanomial_counts(game_scores)
    return MatchResult(
        bot_a=bot_a.name,
        bot_b=bot_b.name,
        games=n_games,
        wins_a=wins_a,
        draws=draws,
        wins_b=wins_b,
        avg_hp_a=sum_hp_a / max(1, n_games),
        avg_hp_b=sum_hp_b / max(1, n_games),
        avg_turns=sum_turns / max(1, n_games),
        ms_per_move_a=(time_a * 1000.0) / max(1, moves_a),
        ms_per_move_b=(time_b * 1000.0) / max(1, moves_b),
        penta_ww=ww,
        penta_wd=wd,
        penta_tie=tie,
        penta_dl=dl,
        penta_ll=ll,
    )


def play_match_batched(
    bot_a: Bot,
    bot_b: Bot,
    n_games: int = 20,
    seed: int = 1000,
    validate: bool = False,
) -> MatchResult:
    """
    Play all `n_games` paired Arena games simultaneously using `select_actions_batch`,
    accelerating GPU bots by 10-20x compared to sequential `play_match`.
    """
    rng = np.random.default_rng(seed)
    states = np.zeros((n_games, defs.STATE_LEN), dtype=np.int8)
    a_is_p1 = np.empty(n_games, dtype=np.bool_)
    active = np.ones(n_games, dtype=np.bool_)

    n_pairs = defs.N_ARMIES * defs.N_ARMIES
    for g in range(n_games):
        pair_idx = g // 2
        pair_seed = seed + pair_idx * 17 + 1
        a1 = (pair_idx // defs.N_ARMIES) % defs.N_ARMIES
        a2 = pair_idx % defs.N_ARMIES
        est.new_game_armies(states[g], pair_seed, a1, a2)
        a_is_p1[g] = (g % 2 == 0)

    alive = np.empty(defs.N_CELLS, dtype=np.int8)
    prebattle = np.empty((defs.N_CELLS, defs.CELL_BYTES), dtype=np.int8)
    dummy_log = np.empty((0, defs.LOG_COLS), dtype=np.int16)

    time_a = 0.0
    time_b = 0.0
    moves_a = 0
    moves_b = 0

    for _ in range(900):
        idx_a: list[int] = []
        idx_b: list[int] = []
        for g in range(n_games):
            if not active[g]:
                continue
            cur_is_p1 = int(states[g, defs.META_PLAYER]) == defs.OWNER_P1
            if cur_is_p1 == bool(a_is_p1[g]):
                idx_a.append(g)
            else:
                idx_b.append(g)

        if not idx_a and not idx_b:
            break

        if idx_a:
            obs_a = mask_hidden_states_batch(states[idx_a], rng)
            t0 = time.perf_counter()
            acts_a = bot_a.select_actions_batch(obs_a, rng)
            time_a += time.perf_counter() - t0
            moves_a += len(idx_a)
            for j, g in enumerate(idx_a):
                if validate:
                    code = int(rules.check_action(states[g], acts_a[j]))
                    if code != rules.ERR_OK:
                        raise ValueError(f"{bot_a.name} illegal action: {rules.ERRORS[code]}")
                rules.step_action(states[g], acts_a[j], alive, prebattle, dummy_log, 0)
                if states[g, defs.META_DONE] != 0:
                    active[g] = False

        if idx_b:
            obs_b = mask_hidden_states_batch(states[idx_b], rng)
            t0 = time.perf_counter()
            acts_b = bot_b.select_actions_batch(obs_b, rng)
            time_b += time.perf_counter() - t0
            moves_b += len(idx_b)
            for j, g in enumerate(idx_b):
                if validate:
                    code = int(rules.check_action(states[g], acts_b[j]))
                    if code != rules.ERR_OK:
                        raise ValueError(f"{bot_b.name} illegal action: {rules.ERRORS[code]}")
                rules.step_action(states[g], acts_b[j], alive, prebattle, dummy_log, 0)
                if states[g, defs.META_DONE] != 0:
                    active[g] = False

    wins_a = draws = wins_b = 0
    sum_hp_a = sum_hp_b = sum_turns = 0
    game_scores: list[float] = []
    for g in range(n_games):
        if states[g, defs.META_DONE] == 0:
            raise RuntimeError(f"Batched game {g} did not terminate within 500 actions")
        w = int(states[g, defs.META_WINNER])
        hp1 = int(rules.hq_hp(states[g], defs.OWNER_P1))
        hp2 = int(rules.hq_hp(states[g], defs.OWNER_P2))
        sum_turns += int(states[g, defs.META_TURN])
        if a_is_p1[g]:
            sum_hp_a += hp1
            sum_hp_b += hp2
            if w == defs.OWNER_P1:
                wins_a += 1
                game_scores.append(1.0)
            elif w == defs.OWNER_P2:
                wins_b += 1
                game_scores.append(0.0)
            else:
                draws += 1
                game_scores.append(0.5)
        else:
            sum_hp_a += hp2
            sum_hp_b += hp1
            if w == defs.OWNER_P2:
                wins_a += 1
                game_scores.append(1.0)
            elif w == defs.OWNER_P1:
                wins_b += 1
                game_scores.append(0.0)
            else:
                draws += 1
                game_scores.append(0.5)

    ww, wd, tie, dl, ll = _pentanomial_counts(game_scores)
    return MatchResult(
        bot_a=bot_a.name,
        bot_b=bot_b.name,
        games=n_games,
        wins_a=wins_a,
        draws=draws,
        wins_b=wins_b,
        avg_hp_a=sum_hp_a / max(1, n_games),
        avg_hp_b=sum_hp_b / max(1, n_games),
        avg_turns=sum_turns / max(1, n_games),
        ms_per_move_a=(time_a * 1000.0) / max(1, moves_a),
        ms_per_move_b=(time_b * 1000.0) / max(1, moves_b),
        penta_ww=ww,
        penta_wd=wd,
        penta_tie=tie,
        penta_dl=dl,
        penta_ll=ll,
    )


def round_robin(
    bots: list[Bot],
    games_per_pair: int = 40,
    seed: int = 1000,
    validate: bool = False,
) -> list[MatchResult]:
    # Warm up JIT on 1 quick game so latency numbers exclude compilation time
    if len(bots) >= 2:
        warm_rng = np.random.default_rng(0)
        for b in bots:
            play_game(b, bots[0], 1, warm_rng, validate=False)

    results = []
    for i in range(len(bots)):
        for j in range(i + 1, len(bots)):
            res = play_match(
                bots[i],
                bots[j],
                n_games=games_per_pair,
                seed=seed + i * 10_000 + j * 100,
                validate=validate,
            )
            results.append(res)
            print(res.summary(), flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Run Neuroshima Hex baseline bots round-robin arena")
    p.add_argument("--games", type=int, default=40, help="Paired games per bot matchup")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--search-depth", type=int, default=2)
    p.add_argument("--beam-width", type=int, default=10)
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()

    bots: list[Bot] = [
        RandomBot(),
        HeuristicBot(),
        SearchBot(depth=args.search_depth, beam_width=args.beam_width),
    ]
    print(f"=== Neuroshima Hex Arena ({args.games} paired games / matchup) ===", flush=True)
    round_robin(bots, games_per_pair=args.games, seed=args.seed, validate=args.validate)


if __name__ == "__main__":
    main()
