"""
nhex.tools.cli: interactive terminal CLI to play simplified Neuroshima Hex
against trained HexHybridNet checkpoints (Gumbel MCTS + Endgame Solver) or
any baseline bot.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .. import defs
from ..bots import (
    Bot,
    EndgameSolverWrapper,
    GumbelMCTSBot,
    HeuristicBot,
    PolicyBot,
    RandomBot,
    SearchBot,
    load_hex_hybrid_checkpoint,
)
from ..bots.arena import mask_hidden_state
from ..game import (
    Game,
    IllegalMove,
    cell_action,
    discard_action,
    end_action,
    move_action,
    place_action,
    token_action,
)
from ..tiles import (
    ATTACK_ROT,
    HP,
    INIT_MASK,
    IS_MOBILE,
    IS_TOKEN,
    NET_ROT,
    PIERCING_ROT,
    RANGED_ROT,
    ROT_PERIOD,
    SHIELD_ROT,
    T_BATTLE,
    TILE_NAMES,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CKPT = PROJECT_ROOT / "runs" / "warmstart_ckpt0_compact" / "checkpoint_0.pt"

_PHASE_NAMES = {
    defs.PHASE_SETUP: "SETUP",
    defs.PHASE_PLAY: "PLAY",
    defs.PHASE_FINAL: "FINAL",
    defs.PHASE_OVERTIME: "OVERTIME",
}
_STAGE_NAMES = {
    defs.STAGE_DISCARD: "DISCARD",
    defs.STAGE_PLACE: "PLACE",
    defs.STAGE_SELECT_TARGET: "SELECT_TARGET",
    defs.STAGE_MOVE_SRC: "MOVE_SRC",
    defs.STAGE_MOVE_DST: "MOVE_DST",
    defs.STAGE_PUSH_SRC: "PUSH_SRC",
    defs.STAGE_PUSH_ENEMY: "PUSH_ENEMY",
    defs.STAGE_PUSH_DST: "PUSH_DST (opp picks)",
    defs.STAGE_MEDIC_PICK: "MEDIC_PICK",
    defs.STAGE_MEDIC_TARGET: "MEDIC_TARGET",
    defs.STAGE_QM_CHOICE: "QM_CHOICE",
    defs.STAGE_MULLIGAN: "MULLIGAN (bad draw: d 0 = redraw all | e = keep)",
}


def _describe_tile(t: int) -> str:
    name = TILE_NAMES[t]
    if IS_TOKEN[t]:
        return f"{name} [instant action token]"
    inits = [str(lvl) for lvl in range(defs.MAX_INITIATIVE, -1, -1) if (int(INIT_MASK[t]) >> lvl) & 1]
    init_s = ",".join(inits) if inits else "-"
    parts = [f"{name} (hp={int(HP[t])}, init={init_s}"]

    def _fmt_dirs(arr, tag):
        hits = [f"d{d}:{int(arr[d])}" for d in range(defs.N_DIRS) if arr[d] > 0]
        if hits:
            parts.append(f"{tag}=[{','.join(hits)}]")

    _fmt_dirs(ATTACK_ROT[t, 0], "melee")
    _fmt_dirs(RANGED_ROT[t, 0], "ranged")
    _fmt_dirs(PIERCING_ROT[t, 0], "pierce")
    _fmt_dirs(NET_ROT[t, 0], "net")
    _fmt_dirs(SHIELD_ROT[t, 0], "shield")
    if IS_MOBILE[t]:
        parts.append("MOBILITY")
    return ", ".join(parts) + ")"


def _print_help() -> None:
    print(
        "\n--- Commands ---\n"
        "  Directions (rot=0): 0=N, 1=NE, 2=SE, 3=S, 4=SW, 5=NW (rot shifts clockwise)\n"
        "  Board edge symbols: 1/2 = melee | r/R = ranged (1st in line) | p/P = piercing (all in line)\n"
        "  In DISCARD stage  : <hand_idx>  (or: d <hand_idx>)\n"
        "  In PLACE stage    : <hand_idx> <cell> [rot=0]   (or: p <hand_idx> <cell> [rot])\n"
        "                      b / t <hand_idx>            (play battle token)\n"
        "                      e / pass                    (end turn)\n"
        "  Utilities         : h (hint from bot) | l (legal summary) | i (help/legend) | q (quit)\n"
    )


def _print_status(g: Game, human_player: int | None, use_color: bool, show_battle: bool) -> None:
    print()
    print(g.render(show_last_battle=show_battle, use_color=use_color))
    phase_s = _PHASE_NAMES.get(g.phase, str(g.phase))
    stage_s = _STAGE_NAMES.get(g.stage, str(g.stage))
    p1_tag = "YOU" if human_player == defs.OWNER_P1 else ("P1" if human_player is None else "BOT")
    p2_tag = "YOU" if human_player == defs.OWNER_P2 else ("P2" if human_player is None else "BOT")
    cur_tag = p1_tag if g.current_player == defs.OWNER_P1 else p2_tag

    final_s = f" | final_left={g.final_left}" if g.phase == defs.PHASE_FINAL else ""
    print(
        f"\nTurn {g.turn} | Phase: {phase_s}{final_s} | Stage: {stage_s} | "
        f"Placements left: {g.placements_left} | Active: P{g.current_player} ({cur_tag})"
    )
    print(
        f"  P1 ({p1_tag}, {g.army_name(defs.OWNER_P1)}) HQ HP: {g.hq_hp(defs.OWNER_P1):2d}/20 | "
        f"deck: {g.deck_left(defs.OWNER_P1):2d} | hand: {g.render_hand(defs.OWNER_P1)}"
    )
    print(
        f"  P2 ({p2_tag}, {g.army_name(defs.OWNER_P2)}) HQ HP: {g.hq_hp(defs.OWNER_P2):2d}/20 | "
        f"deck: {g.deck_left(defs.OWNER_P2):2d} | hand: {g.render_hand(defs.OWNER_P2)}"
    )
    if not g.done:
        print(f"  Active P{g.current_player} hand details:")
        for idx, t in enumerate(g.hand(g.current_player).tolist()):
            print(f"    [{idx}] {_describe_tile(int(t))}")


def _build_opponent(args: argparse.Namespace) -> tuple[Bot | None, object | None, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind = args.opponent.lower()

    if kind == "human":
        return None, None, device
    if kind == "random":
        return RandomBot(), None, device
    if kind == "heuristic":
        return HeuristicBot(), None, device
    if kind == "search2":
        return EndgameSolverWrapper(SearchBot(depth=2, beam_width=10)), None, device
    if kind == "search3":
        return EndgameSolverWrapper(SearchBot(depth=3, beam_width=8)), None, device

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"[cli] Checkpoint not found at {ckpt_path}; falling back to SearchBot(d=3, b=8).")
        return EndgameSolverWrapper(SearchBot(depth=3, beam_width=8)), None, device

    model, ckpt = load_hex_hybrid_checkpoint(ckpt_path, device=device)
    if device.type == "cuda":
        model.enable_cuda_graphs()
    print(
        f"[cli] Loaded HexHybridNet from {ckpt_path.name} on {device} "
        f"(iter={ckpt.get('iteration', '?')}, top1={ckpt.get('val_top1_acc', 0):.1f}%)"
    )

    if kind == "policy":
        return EndgameSolverWrapper(PolicyBot(model, device=device, name="Net-Policy")), model, device

    mcts_bot = GumbelMCTSBot(
        model,
        device=device,
        num_simulations=args.sims,
        max_considered_actions=min(16, max(6, args.sims // 2)),
        num_determinizations=args.det,
        add_gumbel_noise=False,
        name=f"Net-MCTS({args.sims}s)",
    )
    return EndgameSolverWrapper(mcts_bot), model, device


def _parse_human_input(raw: str, g: Game) -> np.ndarray | str:
    s = raw.strip().lower()
    if not s:
        return "empty"
    if s in ("q", "quit", "exit"):
        return "quit"
    if s in ("i", "info", "help", "?"):
        return "help"
    if s in ("l", "legal"):
        return "legal"
    if s in ("h", "hint"):
        return "hint"
    if s in ("e", "end", "pass"):
        return end_action()

    tokens = s.split()
    hand = g.hand(g.current_player).tolist()

    # Shorthand 'b' -> play first battle token in hand
    if tokens[0] in ("b", "battle"):
        for idx, t in enumerate(hand):
            if t == T_BATTLE:
                return token_action(idx)
        return "error: no battle token in hand"

    # Explicit discard
    if tokens[0] in ("d", "discard"):
        if len(tokens) != 2:
            return "error: usage: d <hand_idx>"
        try:
            return discard_action(int(tokens[1]))
        except ValueError:
            return "error: hand_idx must be an integer"

    # Explicit token
    if tokens[0] in ("t", "token"):
        if len(tokens) != 2:
            return "error: usage: t <hand_idx>"
        try:
            return token_action(int(tokens[1]))
        except ValueError:
            return "error: hand_idx must be an integer"

    # Explicit cell selection (board move / target / push / medic)
    if tokens[0] in ("c", "cell"):
        if len(tokens) != 2:
            return "error: usage: c <cell>"
        try:
            return cell_action(int(tokens[1]))
        except ValueError:
            return "error: cell must be an integer"

    # Explicit move destination / QM dir
    if tokens[0] in ("m", "move"):
        if len(tokens) not in (2, 3):
            return "error: usage: m <cell> [rot=0]"
        try:
            return move_action(int(tokens[1]), int(tokens[2]) if len(tokens) == 3 else 0)
        except ValueError:
            return "error: expected integers: m <cell> [rot]"

    # Explicit place
    if tokens[0] in ("p", "place"):
        tokens = tokens[1:]

    # In single-cell sub-stages, bare integer selects cell
    if g.stage in (
        defs.STAGE_SELECT_TARGET,
        defs.STAGE_MOVE_SRC,
        defs.STAGE_PUSH_SRC,
        defs.STAGE_PUSH_ENEMY,
        defs.STAGE_PUSH_DST,
        defs.STAGE_MEDIC_PICK,
        defs.STAGE_MEDIC_TARGET,
    ) and len(tokens) == 1:
        try:
            return cell_action(int(tokens[0]))
        except ValueError:
            return "error: enter a cell index"

    # In MOVE_DST / QM_CHOICE stage, bare '<cell> <rot/dir>' maps to ACT_MOVE
    if g.stage in (defs.STAGE_MOVE_DST, defs.STAGE_QM_CHOICE) and len(tokens) in (1, 2):
        try:
            return move_action(int(tokens[0]), int(tokens[1]) if len(tokens) == 2 else 0)
        except ValueError:
            return "error: enter <cell> <rot/dir>"

    # In MULLIGAN stage, 'mulligan' / 'redraw' / 'y' / '0' redraws entire hand
    if g.stage == defs.STAGE_MULLIGAN and tokens[0] in ("mulligan", "redraw", "y", "yes", "0"):
        return discard_action(0)

    # In DISCARD stage, bare integer discards that index
    if g.stage == defs.STAGE_DISCARD and len(tokens) == 1:
        try:
            return discard_action(int(tokens[0]))
        except ValueError:
            return "error: enter hand index (0, 1, or 2) to discard"

    # Bare '<hand_idx> <cell> [rot]'
    if len(tokens) in (2, 3):
        try:
            h_idx = int(tokens[0])
            cell = int(tokens[1])
            rot = int(tokens[2]) if len(tokens) == 3 else 0
            return place_action(h_idx, cell, rot)
        except ValueError:
            return "error: expected integers: <hand_idx> <cell> [rot]"

    return "error: unrecognized command (type 'i' for help)"


def _print_legal_summary(g: Game) -> None:
    acts = g.legal_actions()
    print(f"  Legal actions ({len(acts)} total):")
    if g.stage == defs.STAGE_DISCARD:
        for a in acts:
            print("   ", g.format_action(a))
        return
    # Group by (kind, hand_idx) so output stays compact
    by_hand: dict[tuple[int, int], list[np.ndarray]] = {}
    for a in acts:
        key = (int(a[defs.ACT_KIND]), int(a[defs.ACT_HAND]))
        by_hand.setdefault(key, []).append(a)
    for (kind, h_idx), group in by_hand.items():
        if kind == defs.ACT_END:
            print("    END TURN (type: e)")
        elif kind == defs.ACT_TOKEN:
            print(f"    TOKEN [{h_idx}] {g.hand_names()[h_idx]} (type: b or t {h_idx})")
        elif kind == defs.ACT_PLACE:
            t_id = int(g.hand()[h_idx])
            cells = sorted({int(a[defs.ACT_CELL]) for a in group})
            period = int(ROT_PERIOD[t_id])
            rot_note = "rot=0" if period == 1 else f"rot=0..{period - 1}"
            print(
                f"    PLACE [{h_idx}] {TILE_NAMES[t_id]} ({rot_note}) -> "
                f"{len(cells)} empty cells: {cells}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive Neuroshima Hex CLI")
    p.add_argument(
        "--opponent",
        type=str,
        default="mcts",
        choices=("mcts", "policy", "search3", "search2", "heuristic", "random", "human"),
        help="Opponent type (default: mcts using Compact Checkpoint 0)",
    )
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    p.add_argument("--sims", type=int, default=24, help="Gumbel MCTS simulations per bot move")
    p.add_argument("--det", type=int, default=1, help="PIMC determinizations for MCTS bot")
    p.add_argument("--side", type=str, default="1", choices=("1", "2", "random"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--hide-eval", action="store_true", help="Hide live neural WDL/HQ evaluation")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    use_color = not args.no_color
    rng = np.random.default_rng(args.seed)

    bot, eval_model, device = _build_opponent(args)
    if bot is None:
        human_player = None
    elif args.side == "random":
        human_player = int(rng.choice([defs.OWNER_P1, defs.OWNER_P2]))
    else:
        human_player = int(args.side)

    game_seed = args.seed if args.seed is not None else int(rng.integers(1, 2**31 - 1))
    g = Game(seed=game_seed)

    print("=" * 72)
    if bot is None:
        print(f"Neuroshima Hex CLI | Human vs Human | seed={game_seed}")
    else:
        print(f"Neuroshima Hex CLI | You=P{human_player} vs {bot.name} | seed={game_seed}")
    print("Type 'i' for controls, 'h' for a bot hint, 'q' to quit.")
    print("=" * 72)

    show_battle = False
    while not g.done:
        _print_status(g, human_player, use_color=use_color, show_battle=show_battle)

        if eval_model is not None and not args.hide_eval:
            _, _, wdl, hq = eval_model.infer_states(g.state[None, :], device=device)
            p_win, p_draw, p_loss = float(wdl[0, 0]), float(wdl[0, 1]), float(wdl[0, 2])
            hq_me, hq_opp = float(hq[0, 0]) * 20.0, float(hq[0, 1]) * 20.0
            print(
                f"  [Net eval for P{g.current_player}] "
                f"W/D/L: {p_win*100:4.1f}% / {p_draw*100:4.1f}% / {p_loss*100:4.1f}% | "
                f"pred final HQ HP: {hq_me:4.1f} vs {hq_opp:4.1f}"
            )

        is_human_turn = (human_player is None) or (g.current_player == human_player)

        if not is_human_turn:
            act = bot.select_action(mask_hidden_state(g.state, rng), rng)
            print(f"\n>>> {bot.name} plays: {g.format_action(act)}")
            g.step(act, validate=True)
            show_battle = g._log_count > 0
            continue

        # Human input loop
        while True:
            prompt = (
                f"\nYour move (P{g.current_player}, DISCARD 0..{len(g.hand())-1}): "
                if g.stage == defs.STAGE_DISCARD
                else f"\nYour move (P{g.current_player}, <hand> <cell> [rot] | b | e | h | i): "
            )
            try:
                raw = input(prompt)
            except EOFError:
                print("\n[cli] EOF reached, exiting.")
                return

            parsed = _parse_human_input(raw, g)
            if isinstance(parsed, str):
                if parsed == "empty":
                    continue
                if parsed == "quit":
                    print("Bye!")
                    return
                if parsed == "help":
                    _print_help()
                    continue
                if parsed == "legal":
                    _print_legal_summary(g)
                    continue
                if parsed == "hint":
                    helper = bot if bot is not None else EndgameSolverWrapper(SearchBot(depth=2, beam_width=10))
                    hint_act = helper.select_action(mask_hidden_state(g.state, rng), rng)
                    print(f"  [Hint] {g.format_action(hint_act)}")
                    continue
                print(f"  {parsed}")
                continue

            err = g.check_action(parsed)
            if err is not None:
                print(f"  Illegal move: {err}")
                continue

            print(f">>> You play: {g.format_action(parsed)}")
            try:
                g.step(parsed, validate=True)
            except IllegalMove as exc:
                print(f"  Illegal move: {exc}")
                continue
            show_battle = g._log_count > 0
            break

    # Game over summary
    _print_status(g, human_player, use_color=use_color, show_battle=True)
    print("\n" + "=" * 72)
    if g.winner == defs.WINNER_DRAW:
        print(f"GAME OVER — DRAW! (HQ HP: P1={g.hq_hp(1)}, P2={g.hq_hp(2)})")
    else:
        win_tag = (
            "YOU WIN!" if human_player == g.winner
            else (f"P{g.winner} WINS!" if human_player is None else f"{bot.name} WINS!")
        )
        print(f"GAME OVER — {win_tag} (HQ HP: P1={g.hq_hp(1)}, P2={g.hq_hp(2)})")
    print("=" * 72)


if __name__ == "__main__":
    main()
