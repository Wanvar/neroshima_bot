"""
nhex.tools.gui: Interactive Tkinter desktop GUI for Neuroshima Hex Engine v3.

Features:
  1. Lobby with independent Army selection for P1 & P2 (supports mirror matchups)
     and independent Controller selection (Human, Random, Heuristic, Search d=2/3,
     AI PolicyBot, AI GumbelMCTS + EndgameSolver).
  2. Army Browser (Przeglądarka Armii) showing procedural hex renders, copy counts,
     interactive +60 deg rotation, and exact directional stats for every tile in
     Hegemony and Borgo.
  3. Strict Checkpoint (.pt) Compatibility Verifier (layout version, feature dims,
     policy size, state_dict dry-run, and tiles_sha256 fingerprint).
  4. Full Interactive 19-Hex Board supporting all Engine v3 stages (Discard, Place,
     Move/Mobility/Transport with live hover preview & mouse-wheel/R rotation,
     Sniper, Grenade, Push Back with opponent selection, Resumable Medic & QM).
"""
from __future__ import annotations

import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch

from .. import board, defs, tiles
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
from ..engine import battle
from ..game import (
    Game,
    cell_action,
    discard_action,
    end_action,
    move_action,
    place_action,
    token_action,
)
from ..models.compat import CheckpointReport, engine_metadata, inspect_checkpoint
from . import hex_draw, sandbox

MID_TURN_SUBSTAGES = (
    defs.STAGE_SELECT_TARGET,
    defs.STAGE_MOVE_SRC,
    defs.STAGE_MOVE_DST,
    defs.STAGE_PUSH_SRC,
    defs.STAGE_PUSH_ENEMY,
    defs.STAGE_PUSH_DST,
    defs.STAGE_MEDIC_PICK,
    defs.STAGE_MEDIC_TARGET,
    defs.STAGE_QM_CHOICE,
    defs.STAGE_CLOWN_CHOICE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONTROLLER_CHOICES = (
    "Człowiek",
    "RandomBot",
    "HeuristicBot (1-ply)",
    "SearchBot (d=2, b=10)",
    "SearchBot (d=3, b=8)",
    "AI PolicyBot (.pt)",
    "AI GumbelMCTS + Solver (.pt)",
)

STAGE_BANNERS = {
    defs.STAGE_DISCARD: ("ODRZUCANIE: kliknij 1 żeton na ręce do odrzucenia", "#8C2D2D"),
    defs.STAGE_PLACE: ("FAZA AKCJI: LPM zagraj kafelek, PPM na ręce = odrzuć, kliknij jednostkę (Ruch) lub Zakończ (E)", "#1F3B5C"),
    defs.STAGE_SELECT_TARGET: ("WYBÓR CELU: kliknij podświetlone pole (Snajper / Granat / Bomba)", "#7A3E12"),
    defs.STAGE_MOVE_SRC: ("RUCH (1/2): kliknij własny żeton (jednostkę, moduł lub Sztab) do przesunięcia", "#1E5245"),
    defs.STAGE_MOVE_DST: ("RUCH (2/2): kliknij pole docelowe (kółko myszy / R / PPM = obrót)", "#1E5245"),
    defs.STAGE_PUSH_SRC: ("ODEPCHNIĘCIE (1/3): kliknij własny niezasieciowany żeton, który odpycha", "#6B4214"),
    defs.STAGE_PUSH_ENEMY: ("ODEPCHNIĘCIE (2/3): kliknij sąsiedniego niezasieciowanego wroga do odepchnięcia", "#6B4214"),
    defs.STAGE_PUSH_DST: ("ODEPCHNIĘCIE (3/3): PRZECIWNIK wybiera pole ucieczki!", "#9A3412"),
    defs.STAGE_MEDIC_PICK: ("MEDYK (obowiązkowy): kliknij swojego Medyka, który ma przejąć obrażenia", "#1B5E3C"),
    defs.STAGE_MEDIC_TARGET: ("MEDYK (obowiązkowy): kliknij ranną jednostkę/Sztab do uratowania", "#1B5E3C"),
    defs.STAGE_QM_CHOICE: ("BITWA — KWATERMISTRZ: kliknij kierunek konwersji ataku albo Pomiń (E)", "#4C2882"),
    defs.STAGE_MULLIGAN: ("PECHOWY DOCIĄG (same żetony akcji): kliknij rękę aby WYMIENIĆ całość, albo Pomiń (E) aby ZACHOWAĆ", "#7C2D12"),
    defs.STAGE_CLOWN_CHOICE: ("BITWA — KLAUN: kliknij Klauna aby EKSPLODOWAĆ (1 rana wszystkim 6 sąsiadom), albo Pomiń (E) = normalny atak", "#A63A14"),
}


def _discover_checkpoints() -> list[str]:
    runs_dir = PROJECT_ROOT / "runs"
    found: list[Path] = []
    if runs_dir.exists():
        found.extend(sorted(runs_dir.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True))
    return [str(p) for p in found]


class NeuroshimaGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Neuroshima Hex 3.0 — Engine v5 (Hegemony, Borgo, Moloch, Outpost)")
        self.geometry("1360x860")
        self.minsize(1160, 740)
        self.configure(bg=hex_draw.BG_MAIN)

        self._configure_ttk_style()

        # One-time precomputation of collision-free flex badge layouts for all (tile_type, rot)
        hex_draw.init_tile_layouts()

        # Model cache keyed by (path_str, device_str)
        self._model_cache: dict[tuple[str, str], tuple[torch.nn.Module, torch.device]] = {}
        self._ckpt_reports: dict[str, CheckpointReport] = {}

        # Active game state
        self.game: Game | None = None
        self.rng = np.random.default_rng()
        self.controllers: dict[int, Bot | None] = {defs.OWNER_P1: None, defs.OWNER_P2: None}
        self.controller_labels: dict[int, str] = {defs.OWNER_P1: "Człowiek", defs.OWNER_P2: "Człowiek"}
        self.eval_model: torch.nn.Module | None = None
        self.eval_device: torch.device | None = None

        # Interactive board state
        self.selected_hand_idx: int | None = None
        self.preview_rot: int = 0
        self.hover_cell: int | None = None
        self.bot_thinking: bool = False
        self.bot_paused: bool = False
        self._bot_job: str | None = None
        self._cell_centers: dict[int, tuple[float, float]] = {}
        self._board_radius: float = 46.0
        self._qm_dir_buttons: list[tuple[float, float, int]] = []  # (x, y, dir)

        # Undo stack & state epoch (works for BOTH classic matches and Manual/Sandbox mode!)
        self._undo_stack: list[dict] = []
        self._max_undo: int = 300
        self._state_epoch: int = 0

        # Manual / Sandbox mode state
        self.var_sandbox_mode = tk.BooleanVar(value=False)
        self.var_sandbox_ask_human_draw = tk.BooleanVar(value=False)
        self.var_first_player = tk.IntVar(value=0)  # 0=Losowo, 1=P1, 2=P2
        self.sandbox_mode: bool = False
        self.var_sb_tool = tk.StringVar(value="play")  # play | add | remove | edit_hp
        self.var_sb_owner = tk.IntVar(value=defs.OWNER_P1)
        self.var_sb_tile = tk.StringVar(value="")
        self.var_sb_remove_to_pile = tk.BooleanVar(value=False)
        self._sb_tile_map: dict[str, int] = {}
        self._ai_turn_locked: bool = False
        self._ai_locked_turn_key: tuple[int, int] | None = None
        self._pending_draw: dict | None = None
        self._draw_dialog_open: bool = False

        # Battle animation state
        self.var_anim_enabled = tk.BooleanVar(value=True)
        self.var_anim_speed = tk.StringVar(value="Normalnie (1×)")
        self._anim_active: bool = False
        self._anim_job: str | None = None
        self._anim_cells: np.ndarray | None = None
        self._anim_pending: np.ndarray | None = None
        self._anim_steps: list[dict] = []
        self._anim_step_idx: int = 0
        self._anim_step_t0: float = 0.0
        self._anim_hit_applied: bool = False
        self._anim_banner_txt: str = ""

        # Browser state
        self._browser_army = tk.IntVar(value=defs.ARMY_HEGEMONY)
        self._browser_cat = tk.StringVar(value="Wszystkie")
        self._browser_rot_by_tile: dict[int, int] = {}

        self._build_ui()
        self._refresh_checkpoint_list()
        self._render_army_browser()

        # Global hotkeys
        self.bind("<KeyPress-r>", lambda _e: self._rotate_preview(1))
        self.bind("<KeyPress-R>", lambda _e: self._rotate_preview(1))
        self.bind("<KeyPress-e>", lambda _e: self._on_end_button())
        self.bind("<KeyPress-E>", lambda _e: self._on_end_button())
        self.bind("<KeyPress-h>", lambda _e: self._on_hint_button())
        self.bind("<KeyPress-H>", lambda _e: self._on_hint_button())
        self.bind("<KeyPress-x>", lambda _e: self._on_discard_selected())
        self.bind("<KeyPress-X>", lambda _e: self._on_discard_selected())
        self.bind("<Control-z>", lambda _e: self._on_undo_button())
        self.bind("<Control-Z>", lambda _e: self._on_undo_button())
        self.bind("<space>", lambda _e: self._skip_battle_animation())

    # ------------------------------------------------------------------ #
    # Styling & Layout
    # ------------------------------------------------------------------ #
    def _configure_ttk_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=hex_draw.BG_MAIN, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=hex_draw.BG_PANEL,
            foreground=hex_draw.TEXT_MUTED,
            padding=(16, 8),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", hex_draw.BG_CARD)],
            foreground=[("selected", hex_draw.TEXT_PRIMARY)],
        )
        style.configure("Dark.TFrame", background=hex_draw.BG_MAIN)
        style.configure("Panel.TFrame", background=hex_draw.BG_PANEL)
        style.configure("Card.TFrame", background=hex_draw.BG_CARD)
        style.configure("TLabel", background=hex_draw.BG_PANEL, foreground=hex_draw.TEXT_PRIMARY, font=("Segoe UI", 9))
        style.configure("Header.TLabel", background=hex_draw.BG_PANEL, foreground=hex_draw.TEXT_PRIMARY, font=("Segoe UI", 11, "bold"))
        style.configure("Muted.TLabel", background=hex_draw.BG_PANEL, foreground=hex_draw.TEXT_MUTED, font=("Segoe UI", 8))
        style.configure("TCombobox", fieldbackground="#121722", background="#242C3D", foreground=hex_draw.TEXT_PRIMARY)

    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.tab_lobby = ttk.Frame(self.notebook, style="Dark.TFrame")
        self.tab_game = ttk.Frame(self.notebook, style="Dark.TFrame")
        self.notebook.add(self.tab_lobby, text="  Konfiguracja i Przeglądarka Armii  ")
        self.notebook.add(self.tab_game, text="  Plansza Gry  ")

        self._build_lobby_tab()
        self._build_game_tab()

    # ------------------------------------------------------------------ #
    # Tab 1: Lobby + Checkpoint Verifier + Army Browser
    # ------------------------------------------------------------------ #
    def _build_lobby_tab(self) -> None:
        left = tk.Frame(self.tab_lobby, bg=hex_draw.BG_PANEL, width=420, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8), pady=4)
        left.pack_propagate(False)

        right = tk.Frame(self.tab_lobby, bg=hex_draw.BG_PANEL, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=4)

        # --- Left: Match Config ---
        tk.Label(
            left, text="Konfiguracja Meczu", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))

        meta = engine_metadata()
        tk.Label(
            left,
            text=(
                f"Silnik v{meta['layout_version']} | TILE_DIM={meta['tile_feat_dim']} | "
                f"POLICY={meta['policy_size']} | hash={meta['tiles_sha256']}"
            ),
            bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_MUTED, font=("Consolas", 8),
        ).pack(anchor="w", padx=14, pady=(0, 10))

        # P1 & P2 selectors
        self.var_p1_army = tk.StringVar(value=tiles.ARMY_NAMES[defs.ARMY_HEGEMONY])
        self.var_p2_army = tk.StringVar(value=tiles.ARMY_NAMES[defs.ARMY_BORGO])
        self.var_p1_ctrl = tk.StringVar(value="Człowiek")
        self.var_p2_ctrl = tk.StringVar(value="SearchBot (d=2, b=10)")

        self._build_player_box(left, "Gracz 1 (P1 — obwódka czerwona)", hex_draw.OWNER_RING[1], self.var_p1_army, self.var_p1_ctrl)
        self._build_player_box(left, "Gracz 2 (P2 — obwódka cyjanowa)", hex_draw.OWNER_RING[2], self.var_p2_army, self.var_p2_ctrl)

        # Quick matchup presets (including mirror matches!)
        preset_row = tk.Frame(left, bg=hex_draw.BG_PANEL)
        preset_row.pack(fill=tk.X, padx=14, pady=(2, 8))
        tk.Label(preset_row, text="Szybki wybór:", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        for lbl, a1, a2 in (
            ("Heg vs Bor", "Hegemony", "Borgo"),
            ("Mirror Heg", "Hegemony", "Hegemony"),
            ("Mirror Bor", "Borgo", "Borgo"),
        ):
            tk.Button(
                preset_row, text=lbl, bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY,
                activebackground="#2E3850", activeforeground="#FFFFFF", relief=tk.FLAT,
                font=("Segoe UI", 8), padx=6, pady=2,
                command=lambda x=a1, y=a2: (self.var_p1_army.set(x), self.var_p2_army.set(y)),
            ).pack(side=tk.LEFT, padx=3)

        # --- Checkpoint selector & compatibility validator ---
        ckpt_box = tk.Frame(left, bg=hex_draw.BG_CARD, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        ckpt_box.pack(fill=tk.X, padx=14, pady=6)

        tk.Label(
            ckpt_box, text="Plik wag dla bota AI (.pt) + Weryfikacja",
            bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY, font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=10, pady=(8, 4))

        self.var_ckpt_path = tk.StringVar(value="")
        path_row = tk.Frame(ckpt_box, bg=hex_draw.BG_CARD)
        path_row.pack(fill=tk.X, padx=10, pady=2)
        self.combo_ckpt = ttk.Combobox(path_row, textvariable=self.var_ckpt_path, width=30)
        self.combo_ckpt.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.combo_ckpt.bind("<<ComboboxSelected>>", lambda _e: self._verify_selected_checkpoint())

        btn_row = tk.Frame(ckpt_box, bg=hex_draw.BG_CARD)
        btn_row.pack(fill=tk.X, padx=10, pady=(4, 4))
        tk.Button(
            btn_row, text="Przeglądaj .pt...", bg="#2A354D", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=8, pady=3, command=self._browse_checkpoint,
        ).pack(side=tk.LEFT)
        tk.Button(
            btn_row, text="Sprawdź", bg="#2A354D", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), padx=8, pady=3, command=self._verify_selected_checkpoint,
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            btn_row, text="Odśwież listę", bg="#2A354D", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), padx=8, pady=3, command=self._refresh_checkpoint_list,
        ).pack(side=tk.LEFT)

        self.lbl_ckpt_status = tk.Label(
            ckpt_box, text="Brak wybranego pliku wag.", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED,
            font=("Segoe UI", 8), wraplength=365, justify=tk.LEFT,
        )
        self.lbl_ckpt_status.pack(anchor="w", padx=10, pady=(2, 8))

        # AI MCTS settings & Seed
        cfg_row = tk.Frame(left, bg=hex_draw.BG_PANEL)
        cfg_row.pack(fill=tk.X, padx=14, pady=6)
        self.var_sims = tk.IntVar(value=32)
        self.var_det = tk.IntVar(value=4)
        self.var_seed = tk.StringVar(value="")

        for label, var, w in (("MCTS sims:", self.var_sims, 5), ("Det:", self.var_det, 4), ("Seed:", self.var_seed, 8)):
            tk.Label(cfg_row, text=label, bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 3))
            tk.Entry(
                cfg_row, textvariable=var, width=w, bg="#121722", fg=hex_draw.TEXT_PRIMARY,
                insertbackground="#FFFFFF", relief=tk.FLAT, font=("Consolas", 9),
            ).pack(side=tk.LEFT, padx=(0, 10))

        # Manual / Sandbox Mode option in Lobby
        sb_lobby = tk.Frame(left, bg=hex_draw.BG_CARD, highlightthickness=1, highlightbackground="#6B4F1D")
        sb_lobby.pack(fill=tk.X, padx=14, pady=(4, 4))
        tk.Checkbutton(
            sb_lobby,
            text="Tryb Manualny / Sandbox (wybór dociągu AI + edytor)",
            variable=self.var_sandbox_mode,
            bg=hex_draw.BG_CARD, fg="#FFD166", selectcolor="#121722",
            activebackground=hex_draw.BG_CARD, activeforeground="#FFE599",
            font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(fill=tk.X, padx=8, pady=(5, 1))
        tk.Checkbutton(
            sb_lobby,
            text="Auto-pytaj też o ręczny dociąg Człowieka (gra fizyczna)",
            variable=self.var_sandbox_ask_human_draw,
            bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED, selectcolor="#121722",
            activebackground=hex_draw.BG_CARD, activeforeground="#FFFFFF",
            font=("Segoe UI", 8), anchor="w",
        ).pack(fill=tk.X, padx=18, pady=(0, 3))

        fp_row = tk.Frame(sb_lobby, bg=hex_draw.BG_CARD)
        fp_row.pack(fill=tk.X, padx=10, pady=(0, 6))
        tk.Label(
            fp_row, text="Kto zaczyna:", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 6))
        for txt, val, fg_col in (
            ("Losowo", 0, hex_draw.TEXT_PRIMARY),
            ("Gracz 1 (P1)", defs.OWNER_P1, hex_draw.OWNER_RING[1]),
            ("Gracz 2 (P2)", defs.OWNER_P2, hex_draw.OWNER_RING[2]),
        ):
            tk.Radiobutton(
                fp_row, text=txt, variable=self.var_first_player, value=val, indicatoron=False,
                bg="#232B3B", fg=fg_col, selectcolor="#3D4C6B",
                activebackground="#323E57", activeforeground="#FFFFFF",
                relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=7, pady=2,
            ).pack(side=tk.LEFT, padx=2)

        # Big Start button
        tk.Button(
            left, text="▶  ROZPOCZNIJ GRĘ", bg="#238636", fg="#FFFFFF",
            activebackground="#2EA043", activeforeground="#FFFFFF",
            relief=tk.FLAT, font=("Segoe UI", 12, "bold"), pady=10,
            command=self._start_game_from_lobby,
        ).pack(fill=tk.X, padx=14, pady=(6, 12))

        # --- Right: Army Browser ---
        top_b = tk.Frame(right, bg=hex_draw.BG_PANEL)
        top_b.pack(fill=tk.X, padx=12, pady=(10, 6))

        tk.Label(
            top_b, text="Przeglądarka Armii", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"),
        ).pack(side=tk.LEFT)

        for aid, aname in enumerate(tiles.ARMY_NAMES):
            tk.Radiobutton(
                top_b, text=f"{aname} (35)", variable=self._browser_army, value=aid,
                indicatoron=False, bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY,
                selectcolor=hex_draw.ARMY_FILL[aid], activeforeground="#FFFFFF",
                font=("Segoe UI", 9, "bold"), padx=12, pady=4, relief=tk.FLAT,
                command=self._render_army_browser,
            ).pack(side=tk.LEFT, padx=(12, 0))

        cat_combo = ttk.Combobox(
            top_b, textvariable=self._browser_cat, state="readonly", width=14,
            values=("Wszystkie", "Sztab (HQ)", "Jednostki", "Moduły", "Żetony akcji"),
        )
        cat_combo.pack(side=tk.RIGHT)
        cat_combo.bind("<<ComboboxSelected>>", lambda _e: self._render_army_browser())

        # Scrollable tile grid
        grid_container = tk.Frame(right, bg=hex_draw.BG_MAIN)
        grid_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 6))

        self.browser_canvas = tk.Canvas(grid_container, bg=hex_draw.BG_MAIN, highlightthickness=0)
        b_scroll = ttk.Scrollbar(grid_container, orient=tk.VERTICAL, command=self.browser_canvas.yview)
        self.browser_inner = tk.Frame(self.browser_canvas, bg=hex_draw.BG_MAIN)
        self.browser_inner.bind(
            "<Configure>",
            lambda _e: self.browser_canvas.configure(scrollregion=self.browser_canvas.bbox("all")),
        )
        self._browser_window = self.browser_canvas.create_window((0, 0), window=self.browser_inner, anchor="nw")
        self.browser_canvas.configure(yscrollcommand=b_scroll.set)
        self.browser_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        b_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.browser_canvas.bind(
            "<MouseWheel>",
            lambda e: self.browser_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

        # Bottom detail box for clicked tile in Army Browser
        detail_bar = tk.Frame(right, bg=hex_draw.BG_CARD, height=112, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        detail_bar.pack(fill=tk.X, padx=12, pady=(0, 10))
        detail_bar.pack_propagate(False)
        self.lbl_browser_detail = tk.Label(
            detail_bar,
            text="Kliknij dowolny kafelek powyżej, aby go obrócić o +60° i zobaczyć dokładne wektory kierunków (d0=N, d1=NE, d2=SE, d3=S, d4=SW, d5=NW).",
            bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY, font=("Consolas", 9),
            justify=tk.LEFT, anchor="nw",
        )
        self.lbl_browser_detail.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

    def _build_player_box(
        self,
        parent: tk.Widget,
        title: str,
        accent_color: str,
        army_var: tk.StringVar,
        ctrl_var: tk.StringVar,
    ) -> None:
        box = tk.Frame(parent, bg=hex_draw.BG_CARD, highlightthickness=1, highlightbackground=accent_color)
        box.pack(fill=tk.X, padx=14, pady=5)
        tk.Label(box, text=title, bg=hex_draw.BG_CARD, fg=accent_color, font=("Segoe UI", 9, "bold")).pack(
            anchor="w", padx=10, pady=(6, 4)
        )
        r1 = tk.Frame(box, bg=hex_draw.BG_CARD)
        r1.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(r1, text="Armia:", width=10, anchor="w", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        ttk.Combobox(r1, textvariable=army_var, values=tiles.ARMY_NAMES, state="readonly", width=24).pack(side=tk.LEFT, fill=tk.X, expand=True)

        r2 = tk.Frame(box, bg=hex_draw.BG_CARD)
        r2.pack(fill=tk.X, padx=10, pady=(2, 8))
        tk.Label(r2, text="Kontroler:", width=10, anchor="w", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=ctrl_var, values=CONTROLLER_CHOICES, state="readonly", width=24).pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ------------------------------------------------------------------ #
    # Checkpoint discovery & validation
    # ------------------------------------------------------------------ #
    def _refresh_checkpoint_list(self) -> None:
        paths = _discover_checkpoints()
        self.combo_ckpt["values"] = paths
        if paths and not self.var_ckpt_path.get():
            self.var_ckpt_path.set(paths[0])
        if self.var_ckpt_path.get():
            self._verify_selected_checkpoint()

    def _browse_checkpoint(self) -> None:
        init_dir = str(PROJECT_ROOT / "runs") if (PROJECT_ROOT / "runs").exists() else str(PROJECT_ROOT)
        path = filedialog.askopenfilename(
            title="Wybierz plik wag HexHybridNet (.pt)",
            initialdir=init_dir,
            filetypes=[("PyTorch Checkpoint", "*.pt"), ("Wszystkie pliki", "*.*")],
        )
        if path:
            self.var_ckpt_path.set(path)
            self._verify_selected_checkpoint()

    def _verify_selected_checkpoint(self) -> CheckpointReport | None:
        path_str = self.var_ckpt_path.get().strip()
        if not path_str:
            self.lbl_ckpt_status.config(text="Brak wybranego pliku wag.", fg=hex_draw.TEXT_MUTED)
            return None
        rep = inspect_checkpoint(path_str)
        self._ckpt_reports[path_str] = rep
        if not rep.compatible:
            self.lbl_ckpt_status.config(text=f"✗ {rep.summary_line()}", fg="#FF6B6B")
        elif rep.warnings:
            self.lbl_ckpt_status.config(text=f"⚠ {rep.summary_line()}", fg="#FFD166")
        else:
            self.lbl_ckpt_status.config(text=f"✓ {rep.summary_line()}", fg="#5CE19A")
        return rep

    def _get_loaded_model(self, path_str: str) -> tuple[torch.nn.Module, torch.device]:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        key = (path_str, str(dev))
        if key not in self._model_cache:
            model, _ = load_hex_hybrid_checkpoint(path_str, device=dev, verify=True)
            if dev.type == "cuda":
                model.enable_cuda_graphs()
            self._model_cache[key] = (model, dev)
        return self._model_cache[key]

    # ------------------------------------------------------------------ #
    # Army Browser rendering
    # ------------------------------------------------------------------ #
    def _render_army_browser(self) -> None:
        for w in self.browser_inner.winfo_children():
            w.destroy()

        aid = self._browser_army.get()
        cat_filter = self._browser_cat.get()

        entries: list[tuple[int, int]] = [(int(tiles.ARMY_HQ[aid]), 1)]
        for t in range(1, tiles.N_TYPES):
            cnt = int(tiles.ARMY_DECK_COUNTS[aid, t])
            if cnt > 0:
                entries.append((t, cnt))

        cat_code = {
            "Sztab (HQ)": tiles.CAT_HQ,
            "Jednostki": tiles.CAT_UNIT,
            "Moduły": tiles.CAT_MODULE,
            "Żetony akcji": tiles.CAT_TOKEN,
        }.get(cat_filter)
        if cat_code is not None:
            entries = [(t, c) for t, c in entries if int(tiles.CATEGORY[t]) == cat_code]

        cols = 4
        for idx, (t, cnt) in enumerate(entries):
            r, c = divmod(idx, cols)
            card = tk.Frame(
                self.browser_inner, bg=hex_draw.BG_CARD,
                highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE,
                width=205, height=192,
            )
            card.grid(row=r, column=c, padx=6, pady=6, sticky="nsew")
            card.pack_propagate(False)

            cv = tk.Canvas(card, width=190, height=132, bg=hex_draw.BG_CARD, highlightthickness=0, cursor="hand2")
            cv.pack(pady=(6, 0))
            rot = self._browser_rot_by_tile.get(t, 0)
            hex_draw.draw_hex_tile(cv, 95, 66, 56, t, rot=rot, army_id=aid)

            spec = tiles.TILE_SPECS[t]
            lbl = hex_draw.SHORT_LABELS.get(spec.name, spec.name)
            lbl_var = tk.StringVar(value=f"{lbl}  ×{cnt}  (rot={rot})")
            tk.Label(
                card, textvariable=lbl_var,
                bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY, font=("Segoe UI", 9, "bold"),
            ).pack()
            sub = f"HP:{spec.hp}  Init:{','.join(map(str, spec.inits)) or '-'}  Per:{int(tiles.ROT_PERIOD[t])}" if spec.category != tiles.CAT_TOKEN else "Instant Action Token"
            tk.Label(
                card, text=sub, bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8),
            ).pack()

            def _on_click(_e, tile_id=t, army=aid, canvas_ref=cv, var_ref=lbl_var, title=lbl, copies=cnt):
                period = int(tiles.ROT_PERIOD[tile_id])
                cur_r = self._browser_rot_by_tile.get(tile_id, 0)
                new_r = (cur_r + 1) % max(1, period)
                self._browser_rot_by_tile[tile_id] = new_r
                canvas_ref.delete("all")
                hex_draw.draw_hex_tile(canvas_ref, 95, 66, 56, tile_id, rot=new_r, army_id=army)
                var_ref.set(f"{title}  ×{copies}  (rot={new_r})")
                self.lbl_browser_detail.config(text=hex_draw.describe_tile_detailed(tile_id))

            cv.bind("<Button-1>", _on_click)
            card.bind("<Button-1>", _on_click)

    # ------------------------------------------------------------------ #
    # Tab 2: Interactive Game Board
    # ------------------------------------------------------------------ #
    def _build_game_tab(self) -> None:
        # Top stage banner
        self.banner_frame = tk.Frame(self.tab_game, bg="#1F3B5C", height=38)
        self.banner_frame.pack(fill=tk.X, padx=4, pady=(4, 6))
        self.banner_frame.pack_propagate(False)
        self.lbl_banner = tk.Label(
            self.banner_frame, text="Rozpocznij grę z zakładki Konfiguracja",
            bg="#1F3B5C", fg="#FFFFFF", font=("Segoe UI", 10, "bold"),
        )
        self.lbl_banner.pack(side=tk.LEFT, padx=14)
        self.lbl_turn_info = tk.Label(
            self.banner_frame, text="", bg="#1F3B5C", fg="#DCE8F8", font=("Consolas", 9, "bold"),
        )
        self.lbl_turn_info.pack(side=tk.RIGHT, padx=14)

        body = tk.Frame(self.tab_game, bg=hex_draw.BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))

        # Left: Main 19-hex board Canvas
        board_wrap = tk.Frame(body, bg=hex_draw.BG_PANEL, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        board_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.board_canvas = tk.Canvas(board_wrap, bg="#0F131B", highlightthickness=0)
        self.board_canvas.pack(fill=tk.BOTH, expand=True)
        self.board_canvas.bind("<Configure>", lambda _e: self._compute_board_layout() if self._anim_active else self._redraw_board())
        self.board_canvas.bind("<Motion>", self._on_board_motion)
        self.board_canvas.bind("<Leave>", self._on_board_leave)
        self.board_canvas.bind("<Button-1>", self._on_board_click)
        self.board_canvas.bind("<Button-3>", self._on_board_right_click)
        self.board_canvas.bind("<MouseWheel>", lambda e: self._rotate_preview(1 if e.delta < 0 else -1))

        # Right: HUD, Hands, Controls, Live Eval & Battle Log
        side = tk.Frame(body, bg=hex_draw.BG_PANEL, width=410, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        side.pack(side=tk.LEFT, fill=tk.Y)
        side.pack_propagate(False)

        # Player status bars
        self.p1_status_lbl = tk.Label(
            side, text="P1: —", bg=hex_draw.BG_CARD, fg=hex_draw.OWNER_RING[1],
            font=("Segoe UI", 10, "bold"), anchor="w", padx=10, pady=6,
        )
        self.p1_status_lbl.pack(fill=tk.X, padx=10, pady=(10, 3))

        self.p2_status_lbl = tk.Label(
            side, text="P2: —", bg=hex_draw.BG_CARD, fg=hex_draw.OWNER_RING[2],
            font=("Segoe UI", 10, "bold"), anchor="w", padx=10, pady=6,
        )
        self.p2_status_lbl.pack(fill=tk.X, padx=10, pady=(0, 6))

        # Live NN Eval bar
        self.lbl_eval = tk.Label(
            side, text="Ocena sieci: (załadowano tylko gdy gra AI)",
            bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_MUTED, font=("Consolas", 8), anchor="w",
        )
        self.lbl_eval.pack(fill=tk.X, padx=10, pady=(0, 6))

        # Active player's hand canvas (clickable hexes)
        tk.Label(side, text="Ręka aktywnego gracza (LPM: zagraj, PPM: odrzuć):", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_PRIMARY, font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=10)
        self.my_hand_canvas = tk.Canvas(side, width=386, height=122, bg="#141925", highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        self.my_hand_canvas.pack(padx=10, pady=(2, 6))
        self.my_hand_canvas.bind("<Button-1>", self._on_hand_click)
        self.my_hand_canvas.bind("<Button-3>", self._on_hand_right_click)

        # Opponent's hand canvas (visible per rule #1!)
        tk.Label(side, text="Ręka przeciwnika (jawna):", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=10)
        self.opp_hand_canvas = tk.Canvas(side, width=386, height=96, bg="#121620", highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        self.opp_hand_canvas.pack(padx=10, pady=(2, 8))

        # Action buttons
        btn_grid = tk.Frame(side, bg=hex_draw.BG_PANEL)
        btn_grid.pack(fill=tk.X, padx=10, pady=2)
        self.btn_rotate = tk.Button(
            btn_grid, text="Obróć (R)", bg="#2A354D", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"), pady=5, command=lambda: self._rotate_preview(1),
        )
        self.btn_rotate.grid(row=0, column=0, sticky="ew", padx=2, pady=2)

        self.btn_end = tk.Button(
            btn_grid, text="Zakończ / Pomiń (E)", bg="#8C3B1C", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"), pady=5, command=self._on_end_button,
        )
        self.btn_end.grid(row=0, column=1, sticky="ew", padx=2, pady=2)

        self.btn_hint = tk.Button(
            btn_grid, text="Podpowiedź (H)", bg="#2B4D3F", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 9), pady=5, command=self._on_hint_button,
        )
        self.btn_hint.grid(row=1, column=0, sticky="ew", padx=2, pady=2)

        self.btn_pause = tk.Button(
            btn_grid, text="Pauza botów", bg="#3A3154", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 9), pady=5, command=self._toggle_pause,
        )
        self.btn_pause.grid(row=1, column=1, sticky="ew", padx=2, pady=2)

        self.btn_undo = tk.Button(
            btn_grid, text="↶ Cofnij (Ctrl+Z)", bg="#5A3E28", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"), pady=4, state=tk.DISABLED, command=self._on_undo_button,
        )
        self.btn_undo.grid(row=2, column=0, sticky="ew", padx=2, pady=2)

        self.btn_sandbox_toggle = tk.Button(
            btn_grid, text="🛠 Sandbox: OFF", bg="#2E3545", fg=hex_draw.TEXT_MUTED, relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), pady=4, command=self._toggle_sandbox_mode_live,
        )
        self.btn_sandbox_toggle.grid(row=2, column=1, sticky="ew", padx=2, pady=2)

        tk.Button(
            btn_grid, text="Nowa partia (te ustawienia)", bg="#22456B", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), pady=4, command=self._start_game_from_lobby,
        ).grid(row=3, column=0, sticky="ew", padx=2, pady=2)

        tk.Button(
            btn_grid, text="← Wróć do Lobby", bg="#262E3F", fg=hex_draw.TEXT_MUTED, relief=tk.FLAT,
            font=("Segoe UI", 8), pady=4, command=lambda: self.notebook.select(self.tab_lobby),
        ).grid(row=3, column=1, sticky="ew", padx=2, pady=2)
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        # Collapsible Manual / Sandbox Toolkit panel (packed only when sandbox_mode is ON)
        self.sandbox_panel = tk.Frame(
            side, bg="#1C2230", highlightthickness=1, highlightbackground="#8C6D23",
        )
        self.lbl_sb_status = tk.Label(
            self.sandbox_panel, text="SANDBOX AKTYWNY", bg="#1C2230", fg="#FFD166",
            font=("Segoe UI", 8, "bold"), anchor="w",
        )
        self.lbl_sb_status.pack(fill=tk.X, padx=6, pady=(4, 2))

        # Pending AI draw / manual draw action button
        self.btn_sb_draw = tk.Button(
            self.sandbox_panel, text="🎯 Wybierz dociąg / zmień rękę", bg="#238636", fg="#FFFFFF",
            activebackground="#2EA043", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), pady=4,
            command=self._on_open_draw_picker_btn,
        )
        self.btn_sb_draw.pack(fill=tk.X, padx=6, pady=(0, 4))

        # Tool mode selector row
        tool_row = tk.Frame(self.sandbox_panel, bg="#1C2230")
        tool_row.pack(fill=tk.X, padx=6, pady=(0, 3))
        self._sb_tool_buttons: list[tk.Radiobutton] = []
        for lbl, val in (("▶ Gra", "play"), ("➕ Dodaj", "add"), ("🗑 Usuń", "remove"), ("❤ HP/Obr", "edit_hp")):
            rb = tk.Radiobutton(
                tool_row, text=lbl, variable=self.var_sb_tool, value=val, indicatoron=False,
                bg="#283145", fg=hex_draw.TEXT_PRIMARY, selectcolor="#8C6D23",
                activebackground="#36425C", activeforeground="#FFFFFF",
                relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=6, pady=2,
                command=self._on_sandbox_tool_changed,
            )
            rb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
            self._sb_tool_buttons.append(rb)

        # Add-tile selector row (Owner + Tile dropdown)
        add_row = tk.Frame(self.sandbox_panel, bg="#1C2230")
        add_row.pack(fill=tk.X, padx=6, pady=(0, 3))
        self.rb_sb_p1 = tk.Radiobutton(
            add_row, text="P1", variable=self.var_sb_owner, value=defs.OWNER_P1, indicatoron=False,
            bg="#262E3F", fg=hex_draw.OWNER_RING[1], selectcolor="#5C2026",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=6, pady=2,
            command=self._refresh_sandbox_tile_choices,
        )
        self.rb_sb_p1.pack(side=tk.LEFT, padx=(0, 2))
        self.rb_sb_p2 = tk.Radiobutton(
            add_row, text="P2", variable=self.var_sb_owner, value=defs.OWNER_P2, indicatoron=False,
            bg="#262E3F", fg=hex_draw.OWNER_RING[2], selectcolor="#184C5C",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=6, pady=2,
            command=self._refresh_sandbox_tile_choices,
        )
        self.rb_sb_p2.pack(side=tk.LEFT, padx=(0, 4))
        self.combo_sb_tile = ttk.Combobox(add_row, textvariable=self.var_sb_tile, state="readonly", width=26)
        self.combo_sb_tile.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Utility row (Pile editor, Remove->pile checkbox, Battle, Swap turn)
        util_row = tk.Frame(self.sandbox_panel, bg="#1C2230")
        util_row.pack(fill=tk.X, padx=6, pady=(0, 5))
        self.btn_sb_pile = tk.Button(
            util_row, text="📦 Kupki/Ręce", bg="#2C4266", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=6, pady=2, command=self._open_pile_editor_dialog,
        )
        self.btn_sb_pile.pack(side=tk.LEFT, padx=(0, 3))
        self.btn_sb_battle = tk.Button(
            util_row, text="⚔ Bitwa", bg="#7A2E2E", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=6, pady=2, command=self._on_sandbox_battle,
        )
        self.btn_sb_battle.pack(side=tk.LEFT, padx=(0, 3))
        self.btn_sb_swap = tk.Button(
            util_row, text="⇄ Tura", bg="#394359", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), padx=6, pady=2, command=self._on_sandbox_swap_player,
        )
        self.btn_sb_swap.pack(side=tk.LEFT, padx=(0, 3))
        self.chk_sb_ret = tk.Checkbutton(
            util_row, text="Usuń→kupka", variable=self.var_sb_remove_to_pile,
            bg="#1C2230", fg=hex_draw.TEXT_MUTED, selectcolor="#121722",
            activebackground="#1C2230", activeforeground="#FFFFFF", font=("Segoe UI", 7),
        )
        self.chk_sb_ret.pack(side=tk.RIGHT)

        # Battle animation controls
        self.anim_row = tk.Frame(side, bg=hex_draw.BG_PANEL)
        anim_row = self.anim_row
        anim_row.pack(fill=tk.X, padx=10, pady=(4, 2))
        tk.Checkbutton(
            anim_row, text="Animuj bitwy", variable=self.var_anim_enabled,
            bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_PRIMARY, selectcolor="#121722",
            activebackground=hex_draw.BG_PANEL, activeforeground="#FFFFFF",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Combobox(
            anim_row, textvariable=self.var_anim_speed, state="readonly", width=13,
            values=("Wolno (0.6×)", "Normalnie (1×)", "Szybko (2×)"),
        ).pack(side=tk.LEFT, padx=6)
        self.btn_skip_anim = tk.Button(
            anim_row, text="Pomiń (Spacja)", bg="#3B2F4A", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), padx=6, pady=2, state=tk.DISABLED,
            command=self._skip_battle_animation,
        )
        self.btn_skip_anim.pack(side=tk.RIGHT)

        # Log text box
        tk.Label(side, text="Log ruchów i bitew:", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=10, pady=(6, 2))
        log_wrap = tk.Frame(side, bg="#0E1118")
        log_wrap.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.txt_log = tk.Text(
            log_wrap, bg="#0E1118", fg="#D0DAEC", font=("Consolas", 8),
            relief=tk.FLAT, state=tk.DISABLED, wrap=tk.WORD,
        )
        l_scroll = ttk.Scrollbar(log_wrap, orient=tk.VERTICAL, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=l_scroll.set)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        l_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    # ------------------------------------------------------------------ #
    # Start game & instantiate bots
    # ------------------------------------------------------------------ #
    def _build_controller(self, kind: str) -> Bot | None:
        if kind == "Człowiek":
            return None
        if kind == "RandomBot":
            return RandomBot()
        if kind.startswith("HeuristicBot"):
            return HeuristicBot()
        if kind.startswith("SearchBot (d=2"):
            return EndgameSolverWrapper(SearchBot(depth=2, beam_width=10))
        if kind.startswith("SearchBot (d=3"):
            return EndgameSolverWrapper(SearchBot(depth=3, beam_width=8))

        # AI bot -> verify checkpoint first!
        path_str = self.var_ckpt_path.get().strip()
        if not path_str:
            raise ValueError("Wybierz najpierw plik wag (.pt) dla bota AI!")
        rep = self._verify_selected_checkpoint()
        if rep is None or not rep.compatible:
            raise ValueError(f"Wybrany plik wag nie pasuje do obecnej architektury:\n{rep.summary_line() if rep else ''}")

        model, dev = self._get_loaded_model(path_str)
        self.eval_model = model
        self.eval_device = dev
        if kind.startswith("AI PolicyBot"):
            return EndgameSolverWrapper(PolicyBot(model, device=dev, name="AI-Policy"))

        sims = max(4, int(self.var_sims.get()))
        det = max(1, int(self.var_det.get()))
        mcts = GumbelMCTSBot(
            model,
            device=dev,
            num_simulations=sims,
            max_considered_actions=min(16, max(6, sims // 2)),
            num_determinizations=det,
            add_gumbel_noise=False,
            name=f"AI-MCTS({sims}s,{det}d)",
        )
        return EndgameSolverWrapper(mcts)

    def _start_game_from_lobby(self) -> None:
        self._bump_epoch()
        self.bot_paused = False
        self.btn_pause.config(text="Pauza botów")
        self.eval_model = None
        self.eval_device = None

        c1_name = self.var_p1_ctrl.get()
        c2_name = self.var_p2_ctrl.get()
        try:
            b1 = self._build_controller(c1_name)
            b2 = self._build_controller(c2_name)
        except Exception as exc:
            messagebox.showerror("Nie można uruchomić bota", str(exc))
            return

        a1 = tiles.ARMY_NAMES.index(self.var_p1_army.get())
        a2 = tiles.ARMY_NAMES.index(self.var_p2_army.get())

        seed_txt = self.var_seed.get().strip()
        try:
            seed = int(seed_txt) if seed_txt else int(np.random.default_rng().integers(1, 2**31 - 1))
        except ValueError:
            messagebox.showerror("Błędny seed", "Seed musi być liczbą całkowitą lub pusty.")
            return

        self.controllers = {defs.OWNER_P1: b1, defs.OWNER_P2: b2}
        self.controller_labels = {defs.OWNER_P1: c1_name, defs.OWNER_P2: c2_name}
        self.rng = np.random.default_rng(seed + 1337)
        self.game = Game(seed=seed, army_p1=a1, army_p2=a2)
        first_p = int(self.var_first_player.get())
        if first_p in (defs.OWNER_P1, defs.OWNER_P2):
            self.game.state[defs.META_PLAYER] = first_p
            self.game.state[defs.META_RETURN_PLAYER] = first_p
        self.selected_hand_idx = None
        self.preview_rot = 0
        self.hover_cell = None

        # Reset Undo stack & Sandbox / AI draw-lock state
        self._undo_stack.clear()
        self.sandbox_mode = bool(self.var_sandbox_mode.get())
        self.var_sb_tool.set("play")
        self.var_sb_owner.set(self.game.current_player)
        self._ai_turn_locked = False
        self._ai_locked_turn_key = None
        self._pending_draw = None
        self._draw_dialog_open = False

        if self.sandbox_mode and self.controllers.get(self.game.current_player) is not None:
            # Pause before AI's opening move so user can edit board/piles or start AI turn
            self._pending_draw = {
                "player": self.game.current_player,
                "kept_count": len(self.game.hand(self.game.current_player)),
                "draw_count": 0,
                "is_ai": True,
                "turn": self.game.turn,
                "reason": "Start tury AI (Sztab)",
            }

        self._clear_log()
        mode_tag = " [TRYB MANUALNY / SANDBOX]" if self.sandbox_mode else ""
        self._append_log(
            f"=== NOWA GRA (seed={seed}){mode_tag} ===\n"
            f"P1: {tiles.ARMY_NAMES[a1]} ({c1_name}) vs P2: {tiles.ARMY_NAMES[a2]} ({c2_name})\n"
            f"Zaczyna: P{self.game.current_player}\n"
        )
        self.notebook.select(self.tab_game)
        self._refresh_game_ui()
        self._schedule_bot_if_needed()

    # ------------------------------------------------------------------ #
    # Game UI refresh & rendering
    # ------------------------------------------------------------------ #
    def _clear_log(self) -> None:
        self.txt_log.config(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.config(state=tk.DISABLED)

    def _append_log(self, text: str) -> None:
        self.txt_log.config(state=tk.NORMAL)
        self.txt_log.insert(tk.END, text)
        self.txt_log.see(tk.END)
        self.txt_log.config(state=tk.DISABLED)

    def _refresh_game_ui(self) -> None:
        g = self.game
        if g is None:
            return

        # Banner
        if g.done:
            if g.winner == defs.WINNER_DRAW:
                btxt = f"KONIEC GRY — REMIS! (HQ HP: P1={g.hq_hp(1)} vs P2={g.hq_hp(2)})"
            else:
                btxt = f"KONIEC GRY — WYGRYWA P{g.winner} ({g.army_name(g.winner)})! (HQ HP: {g.hq_hp(1)} vs {g.hq_hp(2)})"
            bcol = "#1E6F3D"
        elif self.sandbox_mode and self._pending_draw is not None and self._pending_draw.get("is_ai"):
            pd = self._pending_draw
            btxt = (
                f"⏸ SANDBOX — Wybierz dociąg dla AI P{pd['player']} ({g.army_name(pd['player'])}, "
                f"{pd['draw_count']} szt.) aby uruchomić i zablokować turę AI"
            )
            bcol = "#8C5B12"
        elif self.sandbox_mode and self._ai_turn_locked:
            btxt, _ = STAGE_BANNERS.get(g.stage, (f"STAGE {g.stage}", "#3B2667"))
            btxt = f"🔒 TURA AI ZABLOKOWANA [P{g.current_player} — {g.army_name(g.current_player)}]  {btxt}"
            bcol = "#3B2667"
        elif self.sandbox_mode and self.var_sb_tool.get() != "play":
            tmode = self.var_sb_tool.get()
            if tmode == "add":
                btxt = f"🛠 SANDBOX [DODAJ]: P{self.var_sb_owner.get()} — kliknij puste pole (R/PPM/kółko = obrót)"
            elif tmode == "remove":
                dst_s = "wróci na kupkę" if self.var_sb_remove_to_pile.get() else "trafi do odrzuconych"
                btxt = f"🛠 SANDBOX [USUŃ]: kliknij kafelek na planszy aby usunąć ({dst_s})"
            else:
                btxt = "🛠 SANDBOX [HP / OBRÓT]: LPM = +1 rana (-1 HP), PPM = ulecz (+1 HP), kółko/R na polu = obrót"
            bcol = "#6B4F1D"
        else:
            btxt, bcol = STAGE_BANNERS.get(g.stage, (f"STAGE {g.stage}", "#1F3B5C"))
            btxt = f"[P{g.current_player} — {g.army_name(g.current_player)}]  {btxt}"
        self.banner_frame.config(bg=bcol)
        self.lbl_banner.config(text=btxt, bg=bcol)
        phase_s = ("SETUP", "PLAY", "FINAL", "OT")[min(3, g.phase)]
        fl_s = f" (left={g.final_left})" if g.phase == defs.PHASE_FINAL else ""
        self.lbl_turn_info.config(
            text=f"Tura {g.turn} | {phase_s}{fl_s} | Akcje z ręki: {g.placements_left}",
            bg=bcol,
        )

        # Undo button & Sandbox panel sync
        self._sync_undo_and_sandbox_ui()

        # Status bars
        self.p1_status_lbl.config(
            text=f"P1 ({g.army_name(1)}, {self.controller_labels[1]}) | HQ: {g.hq_hp(1):2d}/20 | Stos: {g.deck_left(1):2d}"
        )
        self.p2_status_lbl.config(
            text=f"P2 ({g.army_name(2)}, {self.controller_labels[2]}) | HQ: {g.hq_hp(2):2d}/20 | Stos: {g.deck_left(2):2d}"
        )

        # Live eval
        if self.eval_model is not None and not g.done:
            try:
                _, _, wdl, hq = self.eval_model.infer_states(g.state[None, :], device=self.eval_device)
                self.lbl_eval.config(
                    text=(
                        f"AI Eval (P{g.current_player}): W={wdl[0,0]*100:4.1f}% "
                        f"D={wdl[0,1]*100:4.1f}% L={wdl[0,2]*100:4.1f}% | "
                        f"predHQ={hq[0,0]*20:4.1f} vs {hq[0,1]*20:4.1f}"
                    ),
                    fg="#80ED99",
                )
            except Exception:
                pass

        # Auto-validate selected hand index
        cur_hand = g.hand(g.current_player)
        if self.selected_hand_idx is not None and (
            g.stage != defs.STAGE_PLACE or self.selected_hand_idx >= len(cur_hand)
        ):
            self.selected_hand_idx = None

        self._redraw_hands()
        self._redraw_board()

    def _redraw_hands(self) -> None:
        self.my_hand_canvas.delete("all")
        self.opp_hand_canvas.delete("all")
        g = self.game
        if g is None:
            return

        me = g.current_player
        opp = 3 - me
        my_hand = g.hand(me).tolist()
        opp_hand = g.hand(opp).tolist()
        my_army = g.army(me)
        opp_army = g.army(opp)

        for i, t in enumerate(my_hand):
            cx = 68 + i * 124
            cy = 58
            hl = "#FFD166" if (self.selected_hand_idx == i) else (
                "#FF5E5B" if g.stage in (defs.STAGE_DISCARD, defs.STAGE_MULLIGAN) else None
            )
            hex_draw.draw_hex_tile(
                self.my_hand_canvas, cx, cy, 46, int(t),
                rot=self.preview_rot if self.selected_hand_idx == i else 0,
                owner=me, army_id=my_army, highlight_color=hl,
            )
            self.my_hand_canvas.create_text(
                cx, 111, text=f"[{i}] {hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[t], tiles.TILE_NAMES[t])}",
                fill=hex_draw.TEXT_PRIMARY, font=("Segoe UI", 8, "bold"),
            )

        for i, t in enumerate(opp_hand):
            cx = 68 + i * 124
            cy = 44
            hex_draw.draw_hex_tile(
                self.opp_hand_canvas, cx, cy, 36, int(t), rot=0, owner=opp, army_id=opp_army,
            )
            self.opp_hand_canvas.create_text(
                cx, 86, text=hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[t], tiles.TILE_NAMES[t]),
                fill=hex_draw.TEXT_MUTED, font=("Segoe UI", 7),
            )

    def _compute_board_layout(self) -> None:
        w = max(400, self.board_canvas.winfo_width())
        h = max(400, self.board_canvas.winfo_height())
        # Board spans q in [-2, 2] -> width ~ 8*R; vertical span ~ 5*sqrt(3)*R ~ 8.66*R
        radius = min(w / 8.8, h / 9.4)
        self._board_radius = max(28.0, min(68.0, radius))
        cx, cy = w * 0.5, h * 0.5
        s3 = math.sqrt(3.0)
        self._cell_centers = {}
        for c in range(defs.N_CELLS):
            q = float(board.COORDS[c, 0])
            r = float(board.COORDS[c, 1])
            x = cx + self._board_radius * 1.5 * q
            y = cy + self._board_radius * s3 * (r + q * 0.5)
            self._cell_centers[c] = (x, y)

    def _redraw_board(
        self,
        override_cells: np.ndarray | None = None,
        override_pending: np.ndarray | None = None,
        cell_offsets: dict[int, tuple[float, float]] | None = None,
        cell_scales: dict[int, float] | None = None,
        cell_flashes: dict[int, str] | None = None,
        top_cells: tuple[int, ...] = (),
        anim_overlays: list[dict] | None = None,
    ) -> None:
        self.board_canvas.delete("all")
        self._qm_dir_buttons.clear()
        self._compute_board_layout()

        g = self.game
        R = self._board_radius

        if g is None:
            for c, (x, y) in self._cell_centers.items():
                pts = hex_draw.hex_vertices(x, y, R * 0.95)
                self.board_canvas.create_polygon(pts, fill="#171C28", outline="#283247", width=1.6)
                self.board_canvas.create_text(x, y, text=str(c), fill="#4B5A78", font=("Consolas", 10))
            return

        is_anim = override_cells is not None
        cells = override_cells if is_anim else g.cells
        pending = (
            override_pending
            if override_pending is not None
            else (np.zeros(defs.N_CELLS, dtype=np.int8) if is_anim else g.state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN])
        )
        is_net = np.empty(defs.N_CELLS, dtype=np.int8)
        bm = np.empty(defs.N_CELLS, dtype=np.int8)
        br = np.empty(defs.N_CELLS, dtype=np.int8)
        bi = np.empty(defs.N_CELLS, dtype=np.int8)
        ht = np.empty(defs.N_CELLS, dtype=np.int8)
        hm = np.empty(defs.N_CELLS, dtype=np.int8)
        hq = np.empty(defs.N_CELLS, dtype=np.int8)
        ea = np.empty(defs.N_CELLS, dtype=np.int8)
        mo = np.empty(defs.N_CELLS, dtype=np.int8)
        hr = np.empty(3, dtype=np.int8)
        battle.compute_board_modifiers(cells, is_net, bm, br, bi, ht, hm, hq, ea, mo, hr)

        # Gather legal target highlights (hidden while battle animation plays)
        acts = g.legal_actions() if (not g.done and not is_anim) else np.empty((0, defs.ACTION_LEN), dtype=np.int8)
        legal_place_cells: set[int] = set()
        legal_select_cells: set[int] = set()
        legal_move_cells: set[int] = set()
        legal_qm_dirs: dict[int, set[int]] = {}

        for a in acts:
            k = int(a[defs.ACT_KIND])
            if k == defs.ACT_PLACE and self.selected_hand_idx is not None and int(a[defs.ACT_HAND]) == self.selected_hand_idx:
                legal_place_cells.add(int(a[defs.ACT_CELL]))
            elif k == defs.ACT_SELECT:
                legal_select_cells.add(int(a[defs.ACT_CELL]))
            elif k == defs.ACT_MOVE:
                if g.stage == defs.STAGE_MOVE_DST:
                    legal_move_cells.add(int(a[defs.ACT_CELL]))
                elif g.stage == defs.STAGE_QM_CHOICE:
                    legal_qm_dirs.setdefault(int(a[defs.ACT_CELL]), set()).add(int(a[defs.ACT_ROT]))

        src_cell = -1 if is_anim else int(g.state[defs.META_SRC_CELL])
        aux_cell = -1 if is_anim else int(g.state[defs.META_AUX_CELL])

        # 1. Draw base empty hex sockets first (so lunging/shrinking tiles always sit above the grid)
        for c in range(defs.N_CELLS):
            x, y = self._cell_centers[c]
            t = int(cells[c, defs.COL_TYPE])
            hl = None
            if not is_anim:
                if c == src_cell or c == aux_cell:
                    hl = "#FFD166"
                elif c in legal_place_cells:
                    hl = "#4AE396"
                elif c in legal_move_cells:
                    hl = "#4AE396"
                elif c in legal_select_cells:
                    hl = "#FFA94D" if g.stage != defs.STAGE_PLACE else "#5CE19A"

            if t == defs.T_NONE or (cell_offsets and c in cell_offsets) or (cell_scales and c in cell_scales):
                pts = hex_draw.hex_vertices(x, y, R * 0.95)
                fill_empty = "#1D2C26" if (hl == "#4AE396") else ("#2E2216" if hl else "#161B26")
                out_empty = hl or "#2A344B"
                w_empty = 2.6 if hl else 1.4
                self.board_canvas.create_polygon(pts, fill=fill_empty, outline=out_empty, width=w_empty)
                if t == defs.T_NONE:
                    self.board_canvas.create_text(x, y, text=str(c), fill="#5F7094" if not hl else "#D7F9E9", font=("Consolas", 10, "bold"))

        # 2. Draw occupied tiles (with `top_cells` drawn last so attacking tiles lunge on top!)
        top_set = set(top_cells)
        draw_order = [c for c in range(defs.N_CELLS) if c not in top_set] + [c for c in top_cells if 0 <= c < defs.N_CELLS]
        for c in draw_order:
            t = int(cells[c, defs.COL_TYPE])
            if t == defs.T_NONE:
                continue
            x, y = self._cell_centers[c]
            if cell_offsets and c in cell_offsets:
                ox, oy = cell_offsets[c]
                x += ox
                y += oy
            sc = cell_scales.get(c, 1.0) if cell_scales else 1.0
            if sc <= 0.08:
                continue

            hl = cell_flashes.get(c) if cell_flashes else None
            if hl is None and not is_anim:
                if c == src_cell or c == aux_cell:
                    hl = "#FFD166"
                elif c in legal_select_cells:
                    hl = "#FFA94D" if g.stage != defs.STAGE_PLACE else "#5CE19A"

            owner = int(cells[c, defs.COL_OWNER])
            rot = int(cells[c, defs.COL_ROT])
            dmg = int(cells[c, defs.COL_DMG])
            hex_draw.draw_hex_tile(
                self.board_canvas, x, y, R * sc, t,
                rot=rot, owner=owner, army_id=g.army(owner),
                dmg=dmg, pending_dmg=int(pending[c]),
                buff_m=int(bm[c]), buff_r=int(br[c]), buff_i=int(bi[c]),
                extra_act=int(ea[c]),
                is_netted=bool(is_net[c]),
                is_hijacked=(int(mo[c]) != owner),
                highlight_color=hl,
            )

        # 3. Battle animation overlays (projectiles, impact flashes, floating -dmg / SAVED / X)
        if anim_overlays:
            for ov in anim_overlays:
                kind = ov["kind"]
                if kind == "projectile":
                    self.board_canvas.create_line(
                        ov["x0"], ov["y0"], ov["x1"], ov["y1"],
                        fill=ov["color"], width=4, capstyle=tk.ROUND,
                    )
                    self.board_canvas.create_oval(
                        ov["x1"] - 7, ov["y1"] - 7, ov["x1"] + 7, ov["y1"] + 7,
                        fill="#FFFFFF", outline=ov["color"], width=2.5,
                    )
                elif kind == "beam":
                    self.board_canvas.create_line(
                        ov["x0"], ov["y0"], ov["x1"], ov["y1"],
                        fill=ov["color"], width=ov.get("width", 5), dash=(6, 3),
                    )
                elif kind == "float_text":
                    self.board_canvas.create_text(
                        ov["x"] + 1, ov["y"] + 1, text=ov["text"],
                        fill="#000000", font=("Segoe UI", ov.get("size", 18), "bold"),
                    )
                    self.board_canvas.create_text(
                        ov["x"], ov["y"], text=ov["text"],
                        fill=ov["color"], font=("Segoe UI", ov.get("size", 18), "bold"),
                    )
                elif kind == "death_x":
                    xr, x, y = R * 0.42 * ov.get("scale", 1.0), ov["x"], ov["y"]
                    self.board_canvas.create_line(x - xr, y - xr, x + xr, y + xr, fill="#FF4D4F", width=5, capstyle=tk.ROUND)
                    self.board_canvas.create_line(x - xr, y + xr, x + xr, y - xr, fill="#FF4D4F", width=5, capstyle=tk.ROUND)
                elif kind == "shockwave":
                    rad = ov["r"]
                    self.board_canvas.create_oval(
                        ov["x"] - rad, ov["y"] - rad, ov["x"] + rad, ov["y"] + rad,
                        outline=ov["color"], width=ov.get("width", 5),
                    )

        if is_anim:
            return

        # Hover ghost preview for Sandbox ADD tool, or normal PLACE / MOVE_DST
        if self.sandbox_mode and not self._ai_turn_locked and self.var_sb_tool.get() == "add" and self.hover_cell is not None:
            hc = self.hover_cell
            if int(cells[hc, defs.COL_TYPE]) == defs.T_NONE:
                t_sel = self._sb_tile_map.get(self.var_sb_tile.get())
                if t_sel is not None:
                    hx, hy = self._cell_centers[hc]
                    sb_own = int(self.var_sb_owner.get())
                    rot = self.preview_rot % max(1, int(tiles.ROT_PERIOD[t_sel]))
                    hex_draw.draw_hex_tile(
                        self.board_canvas, hx, hy, R, t_sel, rot=rot,
                        owner=sb_own, army_id=g.army(sb_own),
                        highlight_color="#FFD166", ghost=True,
                    )
        elif not g.done and self._is_human_turn() and self.hover_cell is not None:
            hc = self.hover_cell
            hx, hy = self._cell_centers[hc]
            if g.stage == defs.STAGE_PLACE and self.selected_hand_idx is not None and hc in legal_place_cells:
                t = int(g.hand(g.current_player)[self.selected_hand_idx])
                rot = self.preview_rot % int(tiles.ROT_PERIOD[t])
                hex_draw.draw_hex_tile(
                    self.board_canvas, hx, hy, R, t, rot=rot,
                    owner=g.current_player, army_id=g.army(g.current_player),
                    highlight_color="#FFFFFF", ghost=True,
                )
            elif g.stage == defs.STAGE_MOVE_DST and hc in legal_move_cells and src_cell >= 0:
                t = int(cells[src_cell, defs.COL_TYPE])
                rot = self.preview_rot % int(tiles.ROT_PERIOD[t])
                hex_draw.draw_hex_tile(
                    self.board_canvas, hx, hy, R, t, rot=rot,
                    owner=g.current_player, army_id=g.army(g.current_player),
                    highlight_color="#FFFFFF", ghost=True,
                )

        # Quartermaster clickable direction buttons around the QM-eligible unit
        if not g.done and g.stage == defs.STAGE_QM_CHOICE and self._is_human_turn():
            for uc, dirs in legal_qm_dirs.items():
                ux, uy = self._cell_centers[uc]
                for d in sorted(dirs):
                    ang = hex_draw.DIR_ANGLES_RAD[d]
                    bx = ux + math.cos(ang) * (R * 0.92)
                    by = uy + math.sin(ang) * (R * 0.92)
                    self.board_canvas.create_oval(
                        bx - 13, by - 13, bx + 13, by + 13,
                        fill="#7B2CBF", outline="#FFFFFF", width=2,
                    )
                    self.board_canvas.create_text(bx, by, text=f"d{d}", fill="#FFFFFF", font=("Segoe UI", 8, "bold"))
                    self._qm_dir_buttons.append((bx, by, d))

    # ------------------------------------------------------------------ #
    # User input handlers
    # ------------------------------------------------------------------ #
    def _is_human_turn(self) -> bool:
        if self.game is None or self.game.done or self._anim_active:
            return False
        return self.controllers.get(self.game.current_player) is None

    def _cell_at_xy(self, x: float, y: float) -> int | None:
        best_c = None
        best_d2 = (self._board_radius * 0.96) ** 2
        for c, (cx, cy) in self._cell_centers.items():
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_c = c
        return best_c

    def _rotate_preview(self, delta: int) -> None:
        g = self.game
        if g is None or self._anim_active:
            return
        if self.sandbox_mode and not self._ai_turn_locked:
            tmode = self.var_sb_tool.get()
            if tmode == "add":
                self.preview_rot = (self.preview_rot + delta) % defs.N_ROTS
                self._redraw_board()
                return
            if tmode == "edit_hp" and self.hover_cell is not None:
                hc = self.hover_cell
                if int(g.cells[hc, defs.COL_TYPE]) != defs.T_NONE:
                    self._push_undo(f"[Sandbox] Obrót pole {hc}")
                    t, hp_rem, new_r = sandbox.sandbox_edit_board_tile(g.state, hc, delta_dmg=0, delta_rot=delta)
                    self._append_log(f"[Sandbox] Obrót {tiles.TILE_NAMES[t]} @ {hc} -> rot={new_r}\n")
                    self._refresh_game_ui()
                return
        if g.done or not self._is_human_turn():
            return
        self.preview_rot = (self.preview_rot + delta) % defs.N_ROTS
        self._redraw_hands()
        self._redraw_board()

    def _on_board_right_click(self, event: tk.Event) -> None:
        g = self.game
        if g is None or self._anim_active:
            return
        if self.sandbox_mode and not self._ai_turn_locked and self.var_sb_tool.get() == "edit_hp":
            c = self._cell_at_xy(event.x, event.y)
            if c is not None and int(g.cells[c, defs.COL_TYPE]) != defs.T_NONE:
                self._push_undo(f"[Sandbox] Uleczenie pole {c}")
                t, hp_rem, _ = sandbox.sandbox_edit_board_tile(g.state, c, delta_dmg=-1, delta_rot=0)
                self._append_log(f"[Sandbox] +1 HP: {tiles.TILE_NAMES[t]} @ {c} (HP={hp_rem}/{int(tiles.HP[t])})\n")
                self._refresh_game_ui()
            return
        self._rotate_preview(1)

    def _on_board_motion(self, event: tk.Event) -> None:
        if self._anim_active:
            return
        c = self._cell_at_xy(event.x, event.y)
        if c != self.hover_cell:
            self.hover_cell = c
            self._redraw_board()

    def _on_board_leave(self, _event: tk.Event) -> None:
        if self._anim_active:
            return
        if self.hover_cell is not None:
            self.hover_cell = None
            self._redraw_board()

    def _on_hand_click(self, event: tk.Event) -> None:
        g = self.game
        if g is None or g.done or not self._is_human_turn():
            return
        hand = g.hand(g.current_player).tolist()
        clicked_idx = None
        for i in range(len(hand)):
            cx = 68 + i * 124
            if abs(event.x - cx) <= 52:
                clicked_idx = i
                break
        if clicked_idx is None:
            return

        if g.stage == defs.STAGE_MULLIGAN:
            # Clicking any tile on hand performs full-hand mulligan (ACT_DISCARD(0))
            self._apply_action(discard_action(0), actor_tag=f"P{g.current_player}(Ty)")
            return

        if g.stage == defs.STAGE_DISCARD:
            self._apply_action(discard_action(clicked_idx), actor_tag=f"P{g.current_player}(Ty)")
            return

        if g.stage == defs.STAGE_PLACE:
            t = int(hand[clicked_idx])
            if tiles.IS_TOKEN[t]:
                act = token_action(clicked_idx)
                err = g.check_action(act)
                if err is not None:
                    self._append_log(f"[!] Nie można zagrać {tiles.TILE_NAMES[t]}: {err}\n")
                else:
                    self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")
            else:
                if self.selected_hand_idx == clicked_idx:
                    self.selected_hand_idx = None
                else:
                    self.selected_hand_idx = clicked_idx
                    self.preview_rot = 0
                self._redraw_hands()
                self._redraw_board()

    def _on_hand_right_click(self, event: tk.Event) -> None:
        g = self.game
        if g is None or g.done or not self._is_human_turn() or g.stage != defs.STAGE_PLACE:
            return
        hand = g.hand(g.current_player).tolist()
        for i in range(len(hand)):
            cx = 68 + i * 124
            if abs(event.x - cx) <= 52:
                act = discard_action(i)
                if g.check_action(act) is None:
                    self.selected_hand_idx = None
                    self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")
                return

    def _on_discard_selected(self) -> None:
        g = self.game
        if g is None or g.done or not self._is_human_turn() or g.stage != defs.STAGE_PLACE:
            return
        if self.selected_hand_idx is None:
            return
        act = discard_action(self.selected_hand_idx)
        if g.check_action(act) is None:
            self.selected_hand_idx = None
            self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")

    def _on_board_click(self, event: tk.Event) -> None:
        g = self.game
        if g is None or self._anim_active:
            return

        # Sandbox board editor tools (when enabled and NOT inside a locked AI turn!)
        if self.sandbox_mode and not self._ai_turn_locked and self.var_sb_tool.get() != "play":
            c = self._cell_at_xy(event.x, event.y)
            if c is None:
                return
            tmode = self.var_sb_tool.get()
            try:
                if tmode == "add":
                    t_sel = self._sb_tile_map.get(self.var_sb_tile.get())
                    if t_sel is None:
                        return
                    sb_own = int(self.var_sb_owner.get())
                    rot = self.preview_rot % max(1, int(tiles.ROT_PERIOD[t_sel]))
                    self._push_undo(f"[Sandbox] Dodaj {tiles.TILE_NAMES[t_sel]} @ {c}")
                    src_zone = sandbox.sandbox_place_on_board(g.state, c, sb_own, t_sel, rot=rot)
                    self._append_log(
                        f"[Sandbox] Dodano P{sb_own} {tiles.TILE_NAMES[t_sel]} @ {c} (rot={rot}, z: {src_zone})\n"
                    )
                    self._refresh_game_ui()
                elif tmode == "remove":
                    ret_pile = bool(self.var_sb_remove_to_pile.get())
                    self._push_undo(f"[Sandbox] Usuń pole {c}")
                    t_rem, own_rem = sandbox.sandbox_remove_from_board(g.state, c, return_to_pile=ret_pile)
                    dst_lbl = "kupka" if ret_pile else "odrzucone"
                    self._append_log(f"[Sandbox] Usunięto P{own_rem} {tiles.TILE_NAMES[t_rem]} z pola {c} -> {dst_lbl}\n")
                    self._refresh_game_ui()
                elif tmode == "edit_hp":
                    self._push_undo(f"[Sandbox] -1 HP pole {c}")
                    t_ed, hp_rem, _ = sandbox.sandbox_edit_board_tile(g.state, c, delta_dmg=1, delta_rot=0)
                    self._append_log(f"[Sandbox] -1 HP: {tiles.TILE_NAMES[t_ed]} @ {c} (HP={hp_rem}/{int(tiles.HP[t_ed])})\n")
                    self._refresh_game_ui()
            except ValueError as exc:
                # Roll back the pre-pushed undo entry on validation error
                if self._undo_stack:
                    self._undo_stack.pop()
                self._append_log(f"[Sandbox!] {exc}\n")
                self._sync_undo_and_sandbox_ui()
            return

        if g.done or not self._is_human_turn():
            return

        # Check Quartermaster direction buttons first
        if g.stage == defs.STAGE_QM_CHOICE:
            uc = int(g.state[defs.META_AUX_CELL])
            for bx, by, d in self._qm_dir_buttons:
                if (event.x - bx) ** 2 + (event.y - by) ** 2 <= 16 ** 2:
                    self._apply_action(move_action(uc, d), actor_tag=f"P{g.current_player}(Ty)")
                    return
            return

        c = self._cell_at_xy(event.x, event.y)
        if c is None:
            return

        if g.stage == defs.STAGE_PLACE:
            if self.selected_hand_idx is not None:
                t = int(g.hand(g.current_player)[self.selected_hand_idx])
                rot = self.preview_rot % int(tiles.ROT_PERIOD[t])
                act = place_action(self.selected_hand_idx, c, rot)
                if g.check_action(act) is None:
                    self.selected_hand_idx = None
                    self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")
                    return
            # Otherwise check if clicking a unit with board Mobility / Transport
            act_sel = cell_action(c)
            if g.check_action(act_sel) is None:
                self.selected_hand_idx = None
                self.preview_rot = int(g.cells[c, defs.COL_ROT])
                self._apply_action(act_sel, actor_tag=f"P{g.current_player}(Ty)")
            return

        if g.stage == defs.STAGE_MOVE_DST:
            src = int(g.state[defs.META_SRC_CELL])
            t = int(g.cells[src, defs.COL_TYPE])
            rot = self.preview_rot % int(tiles.ROT_PERIOD[t])
            # If clicking same cell and preview_rot == cur_rot, advance rotation by +1 automatically
            if c == src and rot == int(g.cells[src, defs.COL_ROT]) and int(tiles.ROT_PERIOD[t]) > 1:
                self.preview_rot = (rot + 1) % int(tiles.ROT_PERIOD[t])
                self._redraw_board()
                return
            act = move_action(c, rot)
            if g.check_action(act) is None:
                self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")
            return

        if g.stage in (
            defs.STAGE_SELECT_TARGET,
            defs.STAGE_MOVE_SRC,
            defs.STAGE_PUSH_SRC,
            defs.STAGE_PUSH_ENEMY,
            defs.STAGE_PUSH_DST,
            defs.STAGE_MEDIC_PICK,
            defs.STAGE_MEDIC_TARGET,
            defs.STAGE_CLOWN_CHOICE,
        ):
            act = cell_action(c)
            if g.check_action(act) is None:
                if g.stage == defs.STAGE_MOVE_SRC:
                    self.preview_rot = int(g.cells[c, defs.COL_ROT])
                self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")

    def _on_end_button(self) -> None:
        g = self.game
        if g is None or g.done or not self._is_human_turn():
            return
        act = end_action()
        if g.check_action(act) is None:
            self.selected_hand_idx = None
            self._apply_action(act, actor_tag=f"P{g.current_player}(Ty)")

    def _on_hint_button(self) -> None:
        g = self.game
        if g is None or g.done or not self._is_human_turn():
            return
        helper = (
            self.controllers.get(defs.OWNER_P2)
            or self.controllers.get(defs.OWNER_P1)
            or EndgameSolverWrapper(SearchBot(depth=2, beam_width=10))
        )
        obs = mask_hidden_state(g.state, self.rng)
        act = helper.select_action(obs, self.rng)
        self._append_log(f"[Podpowiedź {helper.name}] {g.format_action(act)}\n")

    def _toggle_pause(self) -> None:
        self.bot_paused = not self.bot_paused
        self.btn_pause.config(text="Wznów boty" if self.bot_paused else "Pauza botów")
        if not self.bot_paused:
            self._schedule_bot_if_needed()

    # ------------------------------------------------------------------ #
    # Battle animation playback (melee lunge, ranged bolt, victim shake, deaths)
    # ------------------------------------------------------------------ #
    def _anim_speed_mult(self) -> float:
        lbl = self.var_anim_speed.get()
        if "0.6" in lbl:
            return 1.65
        if "2×" in lbl:
            return 0.50
        return 1.0

    def _build_battle_anim_steps(self, log_slice: np.ndarray) -> list[dict]:
        """Group battle log events into initiative banners, attacks, medic saves, and batch deaths."""
        steps: list[dict] = []
        i = 0
        n = len(log_slice)
        cur_init = None

        while i < n:
            ev = int(log_slice[i, 0])
            rnd = int(log_slice[i, 1])

            if rnd != cur_init:
                cur_init = rnd
                attackers_in_rnd: list[int] = []
                j = i
                while j < n and int(log_slice[j, 1]) == rnd:
                    if int(log_slice[j, 0]) in (defs.EV_HIT, defs.EV_HIT_RANGED, defs.EV_HIT_PIERCING):
                        src_c = int(log_slice[j, 2])
                        if src_c not in attackers_in_rnd:
                            attackers_in_rnd.append(src_c)
                    j += 1
                steps.append({"type": "init_banner", "rnd": rnd, "attackers": attackers_in_rnd, "dur": 0.36})

            if ev in (defs.EV_HIT, defs.EV_HIT_RANGED, defs.EV_HIT_PIERCING):
                steps.append(
                    {
                        "type": "attack",
                        "ev": ev,
                        "rnd": rnd,
                        "src": int(log_slice[i, 2]),
                        "dir": int(log_slice[i, 3]),
                        "dst": int(log_slice[i, 4]),
                        "dmg": int(log_slice[i, 5]),
                        "dur": 0.50,
                    }
                )
                i += 1
            elif ev in (defs.EV_EXPLOSION, defs.EV_BOMB):
                src_c = int(log_slice[i, 2])
                targets: list[int] = []
                while i < n and int(log_slice[i, 0]) == ev and int(log_slice[i, 1]) == rnd and int(log_slice[i, 2]) == src_c:
                    targets.append(int(log_slice[i, 4]))
                    i += 1
                steps.append(
                    {
                        "type": "blast",
                        "ev": ev,
                        "rnd": rnd,
                        "src": src_c,
                        "targets": targets,
                        "dur": 0.62,
                    }
                )
            elif ev == defs.EV_MEDIC:
                steps.append(
                    {
                        "type": "medic",
                        "rnd": rnd,
                        "medic": int(log_slice[i, 2]),
                        "saved": int(log_slice[i, 4]),
                        "dmg": int(log_slice[i, 5]),
                        "dur": 0.52,
                    }
                )
                i += 1
            elif ev == defs.EV_DEATH:
                # Batch all simultaneous deaths at the end of initiative `rnd`!
                dead_cells: list[int] = []
                while i < n and int(log_slice[i, 0]) == defs.EV_DEATH and int(log_slice[i, 1]) == rnd:
                    dead_cells.append(int(log_slice[i, 2]))
                    i += 1
                steps.append({"type": "deaths", "rnd": rnd, "cells": dead_cells, "dur": 0.52})
            else:
                i += 1
        return steps

    def _start_battle_animation(
        self,
        start_cells: np.ndarray,
        start_pending: np.ndarray,
        log_slice: np.ndarray,
    ) -> None:
        steps = self._build_battle_anim_steps(log_slice)
        if not steps:
            self._refresh_game_ui()
            self._schedule_bot_if_needed()
            return

        self._cancel_battle_animation()
        self._anim_active = True
        self._anim_cells = start_cells.copy()
        self._anim_pending = start_pending.copy()
        self._anim_steps = steps
        self._anim_step_idx = 0
        self._anim_step_t0 = time.perf_counter()
        self._anim_hit_applied = False
        self.btn_skip_anim.config(state=tk.NORMAL)
        self._tick_battle_animation()

    def _cancel_battle_animation(self) -> None:
        if self._anim_job is not None:
            self.after_cancel(self._anim_job)
            self._anim_job = None
        self._anim_active = False
        self._anim_cells = None
        self._anim_pending = None
        self._anim_steps = []
        if hasattr(self, "btn_skip_anim"):
            self.btn_skip_anim.config(state=tk.DISABLED)

    def _skip_battle_animation(self) -> None:
        if not self._anim_active:
            return
        self._cancel_battle_animation()
        self._refresh_game_ui()
        self._schedule_bot_if_needed()

    def _tick_battle_animation(self) -> None:
        self._anim_job = None
        if not self._anim_active or self._anim_cells is None or self.game is None:
            return

        if self._anim_step_idx >= len(self._anim_steps):
            self._cancel_battle_animation()
            self._refresh_game_ui()
            self._schedule_bot_if_needed()
            return

        if not self._cell_centers:
            self._compute_board_layout()

        step = self._anim_steps[self._anim_step_idx]
        dur = max(0.08, step["dur"] * self._anim_speed_mult())
        elapsed = time.perf_counter() - self._anim_step_t0
        p = min(1.0, elapsed / dur)

        offsets: dict[int, tuple[float, float]] = {}
        scales: dict[int, float] = {}
        flashes: dict[int, str] = {}
        top_cells: tuple[int, ...] = ()
        overlays: list[dict] = []

        stype = step["type"]
        rnd = step["rnd"]

        # Update top banner to show live battle initiative segment
        bcol = "#7A1E1E" if stype != "medic" else "#1B5E3C"
        btxt = f"⚔  BITWA — INICJATYWA {rnd}"
        if stype == "attack":
            ev_lbl = "MELEE" if step["ev"] == defs.EV_HIT else ("RANGED" if step["ev"] == defs.EV_HIT_RANGED else "PIERCE")
            btxt += f"   |   {ev_lbl}: pole {step['src']} → pole {step['dst']} (-{step['dmg']} HP)"
        elif stype == "blast":
            lbl_b = "EKSPLOZJA KLAUNA" if step["ev"] == defs.EV_EXPLOSION else "BOMBA (NALOT)"
            btxt = f"💥  {lbl_b} — centrum: pole {step['src']} ({len(step['targets'])} trafień)"
        elif stype == "medic":
            btxt += f"   |   MEDYK (pole {step['medic']}) ratuje pole {step['saved']}!"
        elif stype == "deaths":
            btxt += f"   |   Zniszczone jednostki: {step['cells']}"
        self.banner_frame.config(bg=bcol)
        self.lbl_banner.config(text=btxt, bg=bcol)
        self.lbl_turn_info.config(bg=bcol)

        if stype == "init_banner":
            # Highlight all units about to strike in this initiative segment
            for ac in step.get("attackers", ()):
                flashes[ac] = "#FFD166"

        elif stype == "attack":
            src = step["src"]
            dst = step["dst"]
            dmg = step["dmg"]
            ev = step["ev"]
            sx, sy = self._cell_centers[src]
            dx, dy = self._cell_centers[dst]
            vx, vy = dx - sx, dy - sy
            dist = max(1.0, math.hypot(vx, vy))
            ux, uy = vx / dist, vy / dist

            if ev == defs.EV_HIT:
                # Melee lunge toward victim (0..0.45) then recoil back (0.45..1.0)
                top_cells = (src,)
                flashes[src] = "#FFD166"
                lunge_frac = (p / 0.45) if p < 0.45 else max(0.0, 1.0 - (p - 0.45) / 0.55)
                lunge_px = min(dist * 0.36, self._board_radius * 0.70) * math.sin(lunge_frac * math.pi * 0.5)
                offsets[src] = (ux * lunge_px, uy * lunge_px)
                hit_t = 0.42
            else:
                # Ranged / Piercing projectile + slight attacker recoil
                col = "#FFE45E" if ev == defs.EV_HIT_RANGED else "#D070FF"
                flashes[src] = col
                hit_t = 0.45
                if p < hit_t:
                    frac = p / hit_t
                    px1 = sx + vx * frac
                    py1 = sy + vy * frac
                    tail = max(0.0, frac - 0.25)
                    px0 = sx + vx * tail
                    py0 = sy + vy * tail
                    overlays.append({"kind": "projectile", "x0": px0, "y0": py0, "x1": px1, "y1": py1, "color": col})
                    recoil = math.sin(frac * math.pi) * (self._board_radius * 0.14)
                    offsets[src] = (-ux * recoil, -uy * recoil)

            if p >= hit_t:
                if not self._anim_hit_applied:
                    self._anim_hit_applied = True
                    # Show incoming damage immediately in pending/damage badge
                    if self._anim_pending is not None:
                        self._anim_pending[dst] = min(127, int(self._anim_pending[dst]) + dmg)
                shake_p = (p - hit_t) / max(1e-6, 1.0 - hit_t)
                amp = self._board_radius * 0.17 * (1.0 - shake_p)
                shake_x = math.sin(shake_p * 5.0 * math.pi) * amp
                shake_y = math.cos(shake_p * 4.0 * math.pi) * amp * 0.45
                offsets[dst] = (shake_x, shake_y)
                flashes[dst] = "#FF4D4F"
                overlays.append(
                    {
                        "kind": "float_text",
                        "x": dx,
                        "y": dy - self._board_radius * (0.25 + 0.55 * shake_p),
                        "text": f"-{dmg}",
                        "color": "#FF5E5B",
                        "size": 20,
                    }
                )

        elif stype == "blast":
            src = step["src"]
            targets = step["targets"]
            sx, sy = self._cell_centers[src]
            col = "#FF7A2F" if step["ev"] == defs.EV_EXPLOSION else "#FF4D4F"
            flashes[src] = "#FFD166"
            overlays.append({"kind": "shockwave", "x": sx, "y": sy, "r": self._board_radius * (0.3 + 1.9 * p), "color": col, "width": 6})
            if p >= 0.30:
                if not self._anim_hit_applied:
                    self._anim_hit_applied = True
                    if self._anim_pending is not None:
                        for tc in targets:
                            self._anim_pending[tc] = min(127, int(self._anim_pending[tc]) + 1)
                shake_p = (p - 0.30) / 0.70
                amp = self._board_radius * 0.16 * (1.0 - shake_p)
                for tc in targets:
                    tx, ty = self._cell_centers[tc]
                    offsets[tc] = (math.sin(shake_p * 5.0 * math.pi) * amp, math.cos(shake_p * 4.0 * math.pi) * amp * 0.45)
                    flashes[tc] = col
                    overlays.append(
                        {
                            "kind": "float_text",
                            "x": tx,
                            "y": ty - self._board_radius * (0.25 + 0.50 * shake_p),
                            "text": "-1",
                            "color": "#FFD166",
                            "size": 18,
                        }
                    )

        elif stype == "medic":
            med = step["medic"]
            saved = step["saved"]
            mx, my = self._cell_centers[med]
            sx, sy = self._cell_centers[saved]
            flashes[med] = "#5CE19A"
            flashes[saved] = "#5CE19A"
            overlays.append({"kind": "beam", "x0": mx, "y0": my, "x1": sx, "y1": sy, "color": "#5CE19A", "width": 5})
            if p >= 0.45:
                if not self._anim_hit_applied:
                    self._anim_hit_applied = True
                    if self._anim_pending is not None:
                        self._anim_pending[saved] = 0
                scales[med] = max(0.0, 1.0 - (p - 0.45) / 0.55)
                overlays.append(
                    {
                        "kind": "float_text",
                        "x": sx,
                        "y": sy - self._board_radius * (0.25 + 0.45 * (p - 0.45)),
                        "text": "SAVED!",
                        "color": "#72F5B4",
                        "size": 15,
                    }
                )

        elif stype == "deaths":
            # Apply pending damage to dmg at start of death phase & shrink dead tiles out
            if not self._anim_hit_applied:
                self._anim_hit_applied = True
                if self._anim_pending is not None:
                    for c in range(defs.N_CELLS):
                        pd = int(self._anim_pending[c])
                        if pd > 0 and self._anim_cells[c, defs.COL_TYPE] != defs.T_NONE:
                            self._anim_cells[c, defs.COL_DMG] = min(127, int(self._anim_cells[c, defs.COL_DMG]) + pd)
                        self._anim_pending[c] = 0

            for dc in step["cells"]:
                dx, dy = self._cell_centers[dc]
                flashes[dc] = "#FF4D4F"
                sc = 1.0 if p < 0.35 else max(0.0, 1.0 - (p - 0.35) / 0.65)
                scales[dc] = sc
                overlays.append({"kind": "death_x", "x": dx, "y": dy, "scale": max(0.35, sc)})

        self._redraw_board(
            override_cells=self._anim_cells,
            override_pending=self._anim_pending,
            cell_offsets=offsets,
            cell_scales=scales,
            cell_flashes=flashes,
            top_cells=top_cells,
            anim_overlays=overlays,
        )

        if p >= 1.0:
            # Finalize step mutations on `_anim_cells`
            if stype == "medic":
                self._anim_cells[step["medic"], :] = 0
                if self._anim_pending is not None:
                    self._anim_pending[step["medic"]] = 0
            elif stype == "deaths":
                for dc in step["cells"]:
                    self._anim_cells[dc, :] = 0
            elif stype == "attack":
                # If no deaths step follows in this initiative (e.g. non-lethal hits), flush pending when initiative changes
                nxt = self._anim_steps[self._anim_step_idx + 1] if (self._anim_step_idx + 1 < len(self._anim_steps)) else None
                if nxt is None or nxt["rnd"] != rnd:
                    if self._anim_pending is not None:
                        for c in range(defs.N_CELLS):
                            pd = int(self._anim_pending[c])
                            if pd > 0 and self._anim_cells[c, defs.COL_TYPE] != defs.T_NONE:
                                self._anim_cells[c, defs.COL_DMG] = min(127, int(self._anim_cells[c, defs.COL_DMG]) + pd)
                            self._anim_pending[c] = 0

            self._anim_step_idx += 1
            self._anim_step_t0 = time.perf_counter()
            self._anim_hit_applied = False

        self._anim_job = self.after(16, self._tick_battle_animation)

    # ------------------------------------------------------------------ #
    # Undo stack (Classic + Manual/Sandbox) & Sandbox Tools / Draw Picker
    # ------------------------------------------------------------------ #
    def _bump_epoch(self) -> None:
        """Invalidate any in-flight bot worker or battle animation cleanly."""
        self._state_epoch += 1
        self._cancel_battle_animation()
        if self._bot_job is not None:
            self.after_cancel(self._bot_job)
            self._bot_job = None
        self.bot_thinking = False

    def _push_undo(self, label: str) -> None:
        g = self.game
        if g is None:
            return
        self._undo_stack.append(
            {
                "state": g.state.copy(),
                "ai_turn_locked": self._ai_turn_locked,
                "ai_locked_turn_key": self._ai_locked_turn_key,
                "pending_draw": dict(self._pending_draw) if self._pending_draw is not None else None,
                "label": label,
            }
        )
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def _on_undo_button(self) -> None:
        g = self.game
        if g is None or not self._undo_stack:
            return
        self._bump_epoch()
        snap = self._undo_stack.pop()
        g.state[:] = snap["state"]
        self._ai_turn_locked = bool(snap["ai_turn_locked"])
        self._ai_locked_turn_key = snap["ai_locked_turn_key"]
        self._pending_draw = snap["pending_draw"]
        self.selected_hand_idx = None
        self.hover_cell = None

        # If Undo lands on a bot's turn (classic mode OR inside a locked AI turn), pause auto-play
        # so the bot doesn't immediately re-execute before the user can undo further or edit!
        is_bot_now = self.controllers.get(g.current_player) is not None
        extra_note = ""
        if is_bot_now and not (self.sandbox_mode and self._pending_draw is not None and self._pending_draw.get("is_ai")):
            self.bot_paused = True
            self.btn_pause.config(text="Wznów boty")
            extra_note = " (boty wstrzymane — kliknij Wznów lub Cofnij dalej)"

        self._append_log(f"↶ [Cofnij] Przywrócono stan sprzed: {snap['label']}{extra_note}\n")
        self._refresh_game_ui()

    def _toggle_sandbox_mode_live(self) -> None:
        if self.game is None:
            self.var_sandbox_mode.set(not self.var_sandbox_mode.get())
            return
        if self._ai_turn_locked:
            messagebox.showinfo(
                "Tura AI zablokowana",
                "Poczekaj aż AI zakończy bieżącą turę lub użyj Cofnij (Ctrl+Z).",
            )
            return
        self.sandbox_mode = not self.sandbox_mode
        self.var_sandbox_mode.set(self.sandbox_mode)
        self.var_sb_tool.set("play")
        if not self.sandbox_mode:
            self._pending_draw = None
            self._ai_turn_locked = False
            self._ai_locked_turn_key = None
        elif self.controllers.get(self.game.current_player) is not None and not self.game.done:
            # Entering sandbox on an AI turn: stop auto-play and let user control draw/lock
            self._bump_epoch()
            self._pending_draw = {
                "player": self.game.current_player,
                "kept_count": len(self.game.hand(self.game.current_player)),
                "draw_count": 0,
                "is_ai": True,
                "turn": self.game.turn,
                "reason": "Kontrola tury AI (Sandbox)",
            }
        self._append_log(f"[Tryb] Sandbox {'WŁĄCZONY' if self.sandbox_mode else 'WYŁĄCZONY'}\n")
        self._refresh_game_ui()
        if not self.sandbox_mode:
            self._schedule_bot_if_needed()

    def _on_sandbox_tool_changed(self) -> None:
        self.selected_hand_idx = None
        self.preview_rot = 0
        self._refresh_game_ui()

    def _refresh_sandbox_tile_choices(self) -> None:
        g = self.game
        if g is None:
            return
        p = int(self.var_sb_owner.get())
        aid = g.army(p)
        zones = sandbox.get_zone_counts(g.state, p)
        hq_id = int(tiles.ARMY_HQ[aid])
        cand_ids = [hq_id] + [
            t for t in range(1, tiles.N_TYPES)
            if int(tiles.ARMY_DECK_COUNTS[aid, t]) > 0 and tiles.IS_PLACEABLE[t]
        ]
        prev_tid = self._sb_tile_map.get(self.var_sb_tile.get())
        self._sb_tile_map.clear()
        labels: list[str] = []
        chosen_lbl = ""
        for t in cand_ids:
            u = zones["undrawn"][t]
            h = zones["hand"][t]
            d = zones["discard"][t]
            avail = u + h + d
            short = hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[t], tiles.TILE_NAMES[t])
            lbl = f"{short} [dost:{avail} | k:{u} r:{h} o:{d}]"
            self._sb_tile_map[lbl] = t
            labels.append(lbl)
            if prev_tid == t:
                chosen_lbl = lbl
        self.combo_sb_tile["values"] = labels
        if chosen_lbl:
            self.var_sb_tile.set(chosen_lbl)
        elif labels:
            self.var_sb_tile.set(labels[0])

    def _sync_undo_and_sandbox_ui(self) -> None:
        n_undo = len(self._undo_stack)
        self.btn_undo.config(
            text=f"↶ Cofnij ({n_undo})" if n_undo > 0 else "↶ Cofnij (Ctrl+Z)",
            state=tk.NORMAL if n_undo > 0 else tk.DISABLED,
        )
        if self.sandbox_mode:
            self.btn_sandbox_toggle.config(text="🛠 Sandbox: ON", bg="#8C6D23", fg="#FFFFFF")
            if not self.sandbox_panel.winfo_ismapped():
                self.sandbox_panel.pack(fill=tk.X, padx=10, pady=(4, 2), before=self.anim_row)
            self._refresh_sandbox_tile_choices()

            locked = self._ai_turn_locked
            edit_state = tk.DISABLED if locked else tk.NORMAL
            for rb in self._sb_tool_buttons:
                rb.config(state=edit_state)
            self.rb_sb_p1.config(state=edit_state)
            self.rb_sb_p2.config(state=edit_state)
            self.combo_sb_tile.config(state="disabled" if locked else "readonly")
            self.btn_sb_pile.config(state=edit_state)
            self.btn_sb_battle.config(state=edit_state)
            self.btn_sb_swap.config(state=edit_state)
            self.chk_sb_ret.config(state=edit_state)

            if locked:
                self.lbl_sb_status.config(
                    text="🔒 TURA AI ZABLOKOWANA — AI gra normalnie (Cofnij aby przerwać)",
                    fg="#C792EA",
                )
                self.btn_sb_draw.config(
                    text="🔒 Tura AI w toku...", bg="#3A3154", state=tk.DISABLED,
                )
            elif self._pending_draw is not None and self._pending_draw.get("is_ai"):
                pd = self._pending_draw
                k = int(pd["draw_count"])
                self.lbl_sb_status.config(
                    text=f"⏸ OCZEKIWANIE NA DOCIĄG AI: P{pd['player']} ({pd['reason']}, {k} szt.)",
                    fg="#FFD166",
                )
                self.btn_sb_draw.config(
                    text=f"🎯 Wybierz dociąg AI (P{pd['player']}, {k} szt.) i ZABLOKUJ turę ▶",
                    bg="#238636", state=tk.NORMAL,
                )
            else:
                self.lbl_sb_status.config(
                    text="🛠 SANDBOX GOTOWY — edycja planszy, kupki i dociągów odblokowana",
                    fg="#72F5B4",
                )
                self.btn_sb_draw.config(
                    text="🎯 Ręczny dociąg / zmień rękę aktywnego gracza",
                    bg="#2A5B4C", state=tk.NORMAL,
                )
        else:
            self.btn_sandbox_toggle.config(text="🛠 Sandbox: OFF", bg="#2E3545", fg=hex_draw.TEXT_MUTED)
            if self.sandbox_panel.winfo_ismapped():
                self.sandbox_panel.pack_forget()

    def _on_sandbox_battle(self) -> None:
        g = self.game
        if g is None or self._anim_active or self._ai_turn_locked:
            return
        self._push_undo("[Sandbox] Ręczna Bitwa")
        try:
            finished, log_end = sandbox.sandbox_start_manual_battle(g.state, g._prebattle, g._log)
        except ValueError as exc:
            self._undo_stack.pop()
            self._append_log(f"[Sandbox!] {exc}\n")
            return
        g._log_count = log_end
        self._append_log("[Sandbox] Wywołano Bitwę!\n")
        if g._log_count > 0:
            for line in g.battle_log().splitlines():
                self._append_log(f"  {line}\n")
        if g._log_count > 0 and self.var_anim_enabled.get():
            self._start_battle_animation(
                g._prebattle.copy(),
                np.zeros(defs.N_CELLS, dtype=np.int8),
                g._log[:g._log_count].copy(),
            )
            return
        self._refresh_game_ui()
        self._schedule_bot_if_needed()

    def _on_sandbox_swap_player(self) -> None:
        g = self.game
        if g is None or self._anim_active or self._ai_turn_locked:
            return
        new_p = 3 - g.current_player
        self._push_undo(f"[Sandbox] Zmiana aktywnego gracza -> P{new_p}")
        try:
            sandbox.sandbox_set_active_player(g.state, new_p)
        except ValueError as exc:
            self._undo_stack.pop()
            self._append_log(f"[Sandbox!] {exc}\n")
            return
        self._pending_draw = None
        if self.controllers.get(new_p) is not None and not g.done:
            self._pending_draw = {
                "player": new_p,
                "kept_count": len(g.hand(new_p)),
                "draw_count": 0,
                "is_ai": True,
                "turn": g.turn,
                "reason": "Przełączono turę na AI",
            }
        self._append_log(f"[Sandbox] Aktywny gracz zmieniony na P{new_p} ({g.army_name(new_p)})\n")
        self._refresh_game_ui()

    def _on_open_draw_picker_btn(self) -> None:
        g = self.game
        if g is None or g.done or self._ai_turn_locked:
            return
        if self._pending_draw is not None:
            self._open_draw_picker_dialog(self._pending_draw)
            return
        # Manual draw/edit for active player's current hand
        cur = g.current_player
        hlen = len(g.hand(cur))
        self._open_draw_picker_dialog(
            {
                "player": cur,
                "kept_count": 0,
                "draw_count": hlen,
                "is_ai": self.controllers.get(cur) is not None,
                "turn": g.turn,
                "reason": "Ręczna podmiana ręki",
            }
        )

    def _open_draw_picker_dialog(self, draw_info: dict) -> None:
        g = self.game
        if g is None or g.done or self._draw_dialog_open:
            return
        player = int(draw_info["player"])
        kept_count = int(draw_info["kept_count"])
        draw_count = int(draw_info["draw_count"])
        is_ai = bool(draw_info["is_ai"])
        reason = str(draw_info.get("reason", "Dociąg"))

        hand_now = g.hand(player).tolist()
        kept_count = max(0, min(kept_count, len(hand_now)))
        draw_count = max(0, len(hand_now) - kept_count)
        kept_tiles = [int(x) for x in hand_now[:kept_count]]
        avail_pool = sandbox.get_draw_pool_counts(g.state, player, kept_count)
        total_avail = sum(avail_pool.values())
        army_id = g.army(player)

        self._draw_dialog_open = True
        dlg = tk.Toplevel(self)
        dlg.title(f"Wybór dociągu — P{player} ({g.army_name(player)})")
        dlg.configure(bg=hex_draw.BG_PANEL)
        dlg.geometry("680x540")
        dlg.transient(self)
        dlg.grab_set()

        def _on_close():
            self._draw_dialog_open = False
            dlg.destroy()

        dlg.protocol("WM_DELETE_WINDOW", _on_close)

        # Header
        hdr_bg = "#6B4214" if is_ai else "#1F3B5C"
        hdr = tk.Frame(dlg, bg=hdr_bg)
        hdr.pack(fill=tk.X)
        role_lbl = f"AI ({self.controller_labels[player]})" if is_ai else "Człowiek"
        tk.Label(
            hdr,
            text=f"P{player} {g.army_name(player)} [{role_lbl}]  |  Tura {g.turn}  |  {reason}",
            bg=hdr_bg, fg="#FFFFFF", font=("Segoe UI", 10, "bold"), pady=8, padx=12,
        ).pack(anchor="w")

        info_txt = (
            f"Wybierz dokładnie {draw_count} żeton(y) ze zweryfikowanej kupki gracza P{player} "
            f"(pozostało na kupce: {total_avail} szt.). Zero wyczarowywania spoza talii!"
            if draw_count > 0
            else "Brak nowych żetonów do dobrania w tej turze — zatwierdź aby uruchomić i zablokować turę AI."
        )
        tk.Label(
            dlg, text=info_txt, bg=hex_draw.BG_PANEL, fg="#FFD166" if is_ai else hex_draw.TEXT_PRIMARY,
            font=("Segoe UI", 9), wraplength=640, justify=tk.LEFT,
        ).pack(anchor="w", padx=12, pady=(8, 6))

        # Selected slots row
        slots_frame = tk.Frame(dlg, bg=hex_draw.BG_CARD, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        slots_frame.pack(fill=tk.X, padx=12, pady=(0, 8))
        lbl_slots_hdr = tk.Label(
            slots_frame, text="", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY,
            font=("Segoe UI", 9, "bold"), anchor="w",
        )
        lbl_slots_hdr.pack(fill=tk.X, padx=10, pady=(6, 4))
        slots_row = tk.Frame(slots_frame, bg=hex_draw.BG_CARD)
        slots_row.pack(fill=tk.X, padx=10, pady=(0, 8))

        chosen: list[int] = []

        # Scrollable pool grid
        pool_wrap = tk.Frame(dlg, bg=hex_draw.BG_MAIN, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        pool_wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
        pool_cv = tk.Canvas(pool_wrap, bg=hex_draw.BG_MAIN, highlightthickness=0)
        pool_sb = ttk.Scrollbar(pool_wrap, orient=tk.VERTICAL, command=pool_cv.yview)
        pool_inner = tk.Frame(pool_cv, bg=hex_draw.BG_MAIN)
        pool_inner.bind("<Configure>", lambda _e: pool_cv.configure(scrollregion=pool_cv.bbox("all")))
        pool_cv.create_window((0, 0), window=pool_inner, anchor="nw")
        pool_cv.configure(yscrollcommand=pool_sb.set)
        pool_cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        pool_sb.pack(side=tk.RIGHT, fill=tk.Y)
        pool_cv.bind("<MouseWheel>", lambda e: pool_cv.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        # Bottom controls
        bot_bar = tk.Frame(dlg, bg=hex_draw.BG_PANEL)
        bot_bar.pack(fill=tk.X, padx=12, pady=(0, 10))
        confirm_lbl = "🔒 Zatwierdź dociąg i ZABLOKUJ turę AI ▶" if is_ai else "✓ Zatwierdź wybrany dociąg"
        btn_confirm = tk.Button(
            bot_bar, text=confirm_lbl, bg="#238636", fg="#FFFFFF",
            activebackground="#2EA043", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6,
        )
        btn_confirm.pack(side=tk.RIGHT)

        def _render_picker():
            for w in slots_row.winfo_children():
                w.destroy()
            for w in pool_inner.winfo_children():
                w.destroy()

            lbl_slots_hdr.config(
                text=f"Ręka P{player}: zatrzymane={len(kept_tiles)} | wybrane do dobrania: {len(chosen)}/{draw_count}"
            )

            # Kept tiles (from previous turn / HQ)
            for kt in kept_tiles:
                short = hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[kt], tiles.TILE_NAMES[kt])
                tk.Label(
                    slots_row, text=f"📌 {short}\n(w ręce)", bg="#2A3244", fg="#B0BCD4",
                    font=("Segoe UI", 8, "bold"), padx=10, pady=6, relief=tk.FLAT,
                ).pack(side=tk.LEFT, padx=4)

            # Chosen draw slots
            for idx_c, ct in enumerate(chosen):
                short = hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[ct], tiles.TILE_NAMES[ct])
                tk.Button(
                    slots_row, text=f"✓ {short}\n(kliknij aby usunąć)", bg="#22573A", fg="#FFFFFF",
                    activebackground="#8C2D2D", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=10, pady=5,
                    command=lambda i=idx_c: (chosen.pop(i), _render_picker()),
                ).pack(side=tk.LEFT, padx=4)

            for _ in range(draw_count - len(chosen)):
                tk.Label(
                    slots_row, text="[ wolny slot ]\nwybierz poniżej", bg="#141925", fg="#5F7094",
                    font=("Segoe UI", 8), padx=12, pady=6, highlightthickness=1, highlightbackground="#3A4763",
                ).pack(side=tk.LEFT, padx=4)

            # Remaining pool counts after subtracting `chosen`
            rem_pool = avail_pool.copy()
            for ct in chosen:
                rem_pool[ct] -= 1

            tile_types_sorted = sorted(
                [t for t, c in avail_pool.items() if c > 0],
                key=lambda t: (int(tiles.CATEGORY[t]), tiles.TILE_NAMES[t]),
            )
            cols = 4
            for i_t, tid in enumerate(tile_types_sorted):
                r, c = divmod(i_t, cols)
                rem_c = rem_pool[tid]
                short = hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[tid], tiles.TILE_NAMES[tid])
                cat_col = {
                    tiles.CAT_HQ: "#5E4819",
                    tiles.CAT_UNIT: "#1F3B5C",
                    tiles.CAT_MODULE: "#204A3D",
                    tiles.CAT_TOKEN: "#4D2959",
                }.get(int(tiles.CATEGORY[tid]), "#262E3F")
                can_pick = rem_c > 0 and len(chosen) < draw_count
                btn = tk.Button(
                    pool_inner,
                    text=f"{short}\n×{rem_c} na kupce",
                    width=16, height=3,
                    bg=cat_col if can_pick else "#171B24",
                    fg="#FFFFFF" if can_pick else "#4F5A70",
                    activebackground="#355C8C",
                    relief=tk.FLAT,
                    font=("Segoe UI", 8, "bold"),
                    state=tk.NORMAL if can_pick else tk.DISABLED,
                    command=lambda t_id=tid: (chosen.append(t_id), _render_picker()),
                )
                btn.grid(row=r, column=c, padx=5, pady=5, sticky="nsew")

            btn_confirm.config(state=tk.NORMAL if len(chosen) == draw_count else tk.DISABLED)

        def _fill_random():
            rem_pool = avail_pool.copy()
            for ct in chosen:
                rem_pool[ct] -= 1
            flat = []
            for t_id, cnt in rem_pool.items():
                flat.extend([t_id] * cnt)
            need = draw_count - len(chosen)
            if need > 0 and len(flat) >= need:
                picks = self.rng.choice(flat, size=need, replace=False)
                chosen.extend(int(x) for x in picks)
            _render_picker()

        def _confirm():
            if len(chosen) != draw_count:
                return
            self._push_undo(f"[Sandbox] Dociąg P{player} ({draw_count} szt.)")
            try:
                if draw_count > 0:
                    sandbox.apply_manual_draw(g.state, player, kept_count, chosen)
            except ValueError as exc:
                self._undo_stack.pop()
                messagebox.showerror("Błąd weryfikacji kupki", str(exc), parent=dlg)
                return

            names = ", ".join(hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[t], tiles.TILE_NAMES[t]) for t in chosen)
            self._pending_draw = None
            if is_ai:
                self._ai_turn_locked = True
                self._ai_locked_turn_key = (g.turn, player)
                self.bot_paused = False
                self.btn_pause.config(text="Pauza botów")
                self.var_sb_tool.set("play")
                self._append_log(
                    f"🔒 [Sandbox] Dociąg AI P{player}: [{names or 'Sztab'}] — TURA AI ZABLOKOWANA (normalne zasady)\n"
                )
            else:
                self._append_log(f"🎯 [Sandbox] Ręczny dociąg P{player}: [{names}]\n")

            self._draw_dialog_open = False
            dlg.destroy()
            self._refresh_game_ui()
            self._schedule_bot_if_needed()

        btn_confirm.config(command=_confirm)
        tk.Button(
            bot_bar, text="🎲 Wylosuj z kupki", bg="#2A354D", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=10, pady=6, command=_fill_random,
        ).pack(side=tk.LEFT)
        tk.Button(
            bot_bar, text="↺ Wyczyść", bg="#3A3154", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), padx=10, pady=6, command=lambda: (chosen.clear(), _render_picker()),
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            bot_bar, text="Anuluj (wróć do edycji)", bg="#262E3F", fg=hex_draw.TEXT_MUTED, relief=tk.FLAT,
            font=("Segoe UI", 8), padx=10, pady=6, command=_on_close,
        ).pack(side=tk.LEFT)

        _render_picker()

    def _open_pile_editor_dialog(self) -> None:
        g = self.game
        if g is None or self._ai_turn_locked:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Edytor Kupek i Rąk (Ścisła konserwacja 35 żetonów)")
        dlg.configure(bg=hex_draw.BG_PANEL)
        dlg.geometry("760x580")
        dlg.transient(self)
        dlg.grab_set()

        p_var = tk.IntVar(value=g.current_player)
        top = tk.Frame(dlg, bg=hex_draw.BG_PANEL)
        top.pack(fill=tk.X, padx=12, pady=8)
        tk.Label(
            top, text="Edytujesz talię gracza:", bg=hex_draw.BG_PANEL, fg=hex_draw.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        lbl_check = tk.Label(top, text="", bg=hex_draw.BG_PANEL, fg="#5CE19A", font=("Consolas", 9, "bold"))
        lbl_check.pack(side=tk.RIGHT)

        hand_frame = tk.Frame(dlg, bg=hex_draw.BG_CARD, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        hand_frame.pack(fill=tk.X, padx=12, pady=(0, 8))
        hand_row = tk.Frame(hand_frame, bg=hex_draw.BG_CARD)
        hand_row.pack(fill=tk.X, padx=10, pady=6)

        list_wrap = tk.Frame(dlg, bg=hex_draw.BG_MAIN, highlightthickness=1, highlightbackground=hex_draw.BORDER_SUBTLE)
        list_wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
        cv = tk.Canvas(list_wrap, bg=hex_draw.BG_MAIN, highlightthickness=0)
        sb = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=cv.yview)
        inner = tk.Frame(cv, bg=hex_draw.BG_MAIN)
        inner.bind("<Configure>", lambda _e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=inner, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        cv.bind("<MouseWheel>", lambda e: cv.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        def _do_op(label: str, fn):
            self._push_undo(f"[Kupka] {label}")
            try:
                fn()
            except ValueError as exc:
                self._undo_stack.pop()
                messagebox.showerror("Nie można wykonać", str(exc), parent=dlg)
                return
            self._append_log(f"[Kupka] {label}\n")
            self._refresh_game_ui()
            _render()

        def _render():
            for w in hand_row.winfo_children():
                w.destroy()
            for w in inner.winfo_children():
                w.destroy()

            p = int(p_var.get())
            aid = g.army(p)
            zones = sandbox.get_zone_counts(g.state, p)
            ok = sandbox.verify_deck_conservation(g.state, p)
            u_tot = sum(zones["undrawn"].values())
            h_tot = sum(zones["hand"].values())
            b_tot = sum(zones["board"].values())
            d_tot = sum(zones["discard"].values())
            lbl_check.config(
                text=f"Kupka:{u_tot} | Ręka:{h_tot} | Plansza:{b_tot} | Odrz.:{d_tot}  [Σ={u_tot+h_tot+b_tot+d_tot}/35 {'✓' if ok else '✗'}]",
                fg="#5CE19A" if ok else "#FF6B6B",
            )

            tk.Label(
                hand_row, text=f"Ręka P{p} ({h_tot}/3):", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"),
            ).pack(side=tk.LEFT, padx=(0, 8))
            h_list = g.hand(p).tolist()
            if not h_list:
                tk.Label(hand_row, text="(pusta)", bg=hex_draw.BG_CARD, fg=hex_draw.TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
            for hi, ht in enumerate(h_list):
                short = hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[ht], tiles.TILE_NAMES[ht])
                box = tk.Frame(hand_row, bg="#243047", padx=6, pady=4)
                box.pack(side=tk.LEFT, padx=4)
                tk.Label(box, text=f"[{hi}] {short}", bg="#243047", fg="#FFFFFF", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 4))
                tk.Button(
                    box, text="→Kupka", bg="#2B4D3F", fg="#FFFFFF", relief=tk.FLAT, font=("Segoe UI", 7),
                    command=lambda idx=hi, pl=p, nm=short: _do_op(
                        f"P{pl} Ręka→Kupka ({nm})", lambda: sandbox.move_hand_to_pile(g.state, pl, idx)
                    ),
                ).pack(side=tk.LEFT, padx=1)
                tk.Button(
                    box, text="→Odrz.", bg="#6E2B2B", fg="#FFFFFF", relief=tk.FLAT, font=("Segoe UI", 7),
                    command=lambda idx=hi, pl=p, nm=short: _do_op(
                        f"P{pl} Ręka→Odrzucone ({nm})", lambda: sandbox.move_hand_to_discard(g.state, pl, idx)
                    ),
                ).pack(side=tk.LEFT, padx=1)

            # Table header
            for col_i, htxt in enumerate(("Żeton", "Kupka", "Ręka", "Plansza", "Odrz.", "Akcje (Kupka / Ręka / Odrzucone)")):
                tk.Label(
                    inner, text=htxt, bg="#1C2230", fg="#A8B6D0",
                    font=("Segoe UI", 8, "bold"), padx=8, pady=4,
                ).grid(row=0, column=col_i, sticky="ew")

            off_counts = sandbox.official_army_counts(aid)
            tids = sorted(off_counts.keys(), key=lambda t: (int(tiles.CATEGORY[t]), tiles.TILE_NAMES[t]))
            for row_i, tid in enumerate(tids, start=1):
                bg_r = "#141925" if row_i % 2 == 1 else "#181E2C"
                short = hex_draw.SHORT_LABELS.get(tiles.TILE_NAMES[tid], tiles.TILE_NAMES[tid])
                u_c, h_c, b_c, d_c = zones["undrawn"][tid], zones["hand"][tid], zones["board"][tid], zones["discard"][tid]
                tk.Label(inner, text=short, bg=bg_r, fg="#FFFFFF", font=("Segoe UI", 8, "bold"), anchor="w", padx=8).grid(row=row_i, column=0, sticky="ew")
                tk.Label(inner, text=str(u_c), bg=bg_r, fg="#72F5B4" if u_c > 0 else "#4F5A70", font=("Consolas", 9, "bold"), width=6).grid(row=row_i, column=1)
                tk.Label(inner, text=str(h_c), bg=bg_r, fg="#FFD166" if h_c > 0 else "#4F5A70", font=("Consolas", 9), width=5).grid(row=row_i, column=2)
                tk.Label(inner, text=str(b_c), bg=bg_r, fg="#7CC6FE" if b_c > 0 else "#4F5A70", font=("Consolas", 9), width=6).grid(row=row_i, column=3)
                tk.Label(inner, text=str(d_c), bg=bg_r, fg="#FF8A80" if d_c > 0 else "#4F5A70", font=("Consolas", 9), width=6).grid(row=row_i, column=4)

                act_f = tk.Frame(inner, bg=bg_r)
                act_f.grid(row=row_i, column=5, sticky="w", padx=6, pady=2)
                tk.Button(
                    act_f, text="+ Wstaw na kupkę", bg="#236647" if d_c > 0 else "#1E2430",
                    fg="#FFFFFF" if d_c > 0 else "#4F5A70", relief=tk.FLAT, font=("Segoe UI", 7, "bold"), padx=6,
                    state=tk.NORMAL if d_c > 0 else tk.DISABLED,
                    command=lambda t_id=tid, pl=p, nm=short: _do_op(
                        f"P{pl} Odrzucone→Kupka ({nm})", lambda: sandbox.move_discard_to_pile(g.state, pl, t_id)
                    ),
                ).pack(side=tk.LEFT, padx=2)
                tk.Button(
                    act_f, text="- Usuń z kupki", bg="#6B3232" if u_c > 0 else "#1E2430",
                    fg="#FFFFFF" if u_c > 0 else "#4F5A70", relief=tk.FLAT, font=("Segoe UI", 7), padx=6,
                    state=tk.NORMAL if u_c > 0 else tk.DISABLED,
                    command=lambda t_id=tid, pl=p, nm=short: _do_op(
                        f"P{pl} Kupka→Odrzucone ({nm})", lambda: sandbox.move_pile_to_discard(g.state, pl, t_id)
                    ),
                ).pack(side=tk.LEFT, padx=2)
                can_draw = u_c > 0 and h_tot < defs.HAND_SIZE
                tk.Button(
                    act_f, text="→ Dobierz na rękę", bg="#2A4D7A" if can_draw else "#1E2430",
                    fg="#FFFFFF" if can_draw else "#4F5A70", relief=tk.FLAT, font=("Segoe UI", 7, "bold"), padx=6,
                    state=tk.NORMAL if can_draw else tk.DISABLED,
                    command=lambda t_id=tid, pl=p, nm=short: _do_op(
                        f"P{pl} Kupka→Ręka ({nm})", lambda: sandbox.move_pile_to_hand(g.state, pl, t_id)
                    ),
                ).pack(side=tk.LEFT, padx=2)

        for pl, col in ((defs.OWNER_P1, hex_draw.OWNER_RING[1]), (defs.OWNER_P2, hex_draw.OWNER_RING[2])):
            tk.Radiobutton(
                top, text=f"P{pl} ({g.army_name(pl)})", variable=p_var, value=pl, indicatoron=False,
                bg=hex_draw.BG_CARD, fg=col, selectcolor="#2B364D",
                relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=3, command=_render,
            ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            dlg, text="Zamknij", bg="#262E3F", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"), pady=6, command=dlg.destroy,
        ).pack(fill=tk.X, padx=12, pady=(0, 10))
        _render()

    # ------------------------------------------------------------------ #
    # Action application & async bot stepping (with Blind Judge masking!)
    # ------------------------------------------------------------------ #
    def _apply_action(self, act: np.ndarray, actor_tag: str) -> None:
        g = self.game
        if g is None or g.done:
            return
        desc = g.format_action(act)
        turn_before = g.turn
        player_before = g.current_player
        stage_before = g.stage
        hlen_before = {defs.OWNER_P1: len(g.hand(defs.OWNER_P1)), defs.OWNER_P2: len(g.hand(defs.OWNER_P2))}
        was_in_battle = int(g.state[defs.META_BATTLE_INIT]) >= 0
        before_cells = g.cells.copy()
        before_pending = g.state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN].copy()

        # Push Undo snapshot BEFORE stepping!
        self._push_undo(f"T{turn_before:02d} {actor_tag}: {desc}")
        self._state_epoch += 1

        g.step(act, validate=True)
        self._append_log(f"T{turn_before:02d} {actor_tag}: {desc}\n")
        if g._log_count > 0:
            self._append_log("  --- BITWA ---\n")
            for line in g.battle_log().splitlines():
                self._append_log(f"  {line}\n")
        if g.done:
            self._ai_turn_locked = False
            self._ai_locked_turn_key = None
            self._pending_draw = None
            self._append_log(
                f"=== KONIEC GRY: Winner=P{g.winner} | HQ HP P1={g.hq_hp(1)} vs P2={g.hq_hp(2)} ===\n"
            )
        elif self.sandbox_mode:
            # Check if a locked AI turn finished (turn advanced or Mulligan redraw occurred!)
            is_substage = (int(g.state[defs.META_BATTLE_INIT]) >= 0) or (g.stage in MID_TURN_SUBSTAGES)
            turn_changed = (g.turn != turn_before)
            mulligan_redrew = (
                stage_before == defs.STAGE_MULLIGAN
                and int(act[defs.ACT_KIND]) == defs.ACT_DISCARD
            )

            if turn_changed and not is_substage:
                self._ai_turn_locked = False
                self._ai_locked_turn_key = None
                self._pending_draw = None

                new_p = g.current_player
                kept = hlen_before[new_p]
                new_hlen = len(g.hand(new_p))
                k_drawn = max(0, new_hlen - kept)
                is_ai_now = self.controllers.get(new_p) is not None
                if is_ai_now:
                    self._pending_draw = {
                        "player": new_p,
                        "kept_count": kept,
                        "draw_count": k_drawn,
                        "is_ai": True,
                        "turn": g.turn,
                        "reason": "Dociąg nowej tury AI" if k_drawn > 0 else "Start tury AI (brak nowych żetonów)",
                    }
                elif k_drawn > 0 and self.var_sandbox_ask_human_draw.get():
                    self._pending_draw = {
                        "player": new_p,
                        "kept_count": kept,
                        "draw_count": k_drawn,
                        "is_ai": False,
                        "turn": g.turn,
                        "reason": "Ręczny dociąg Człowieka",
                    }
            elif mulligan_redrew:
                # Mulligan discarded whole hand & redrew k new tiles -> pause & ask user to pick them!
                cur_p = g.current_player
                k_drawn = len(g.hand(cur_p))
                is_ai_now = self.controllers.get(cur_p) is not None
                if is_ai_now:
                    self._ai_turn_locked = False
                    self._ai_locked_turn_key = None
                    self._pending_draw = {
                        "player": cur_p,
                        "kept_count": 0,
                        "draw_count": k_drawn,
                        "is_ai": True,
                        "turn": g.turn,
                        "reason": "Mulligan AI (wymiana ręki)",
                    }
                elif k_drawn > 0 and self.var_sandbox_ask_human_draw.get():
                    self._pending_draw = {
                        "player": cur_p,
                        "kept_count": 0,
                        "draw_count": k_drawn,
                        "is_ai": False,
                        "turn": g.turn,
                        "reason": "Mulligan Człowieka",
                    }

        if g._log_count > 0 and self.var_anim_enabled.get():
            anim_start_cells = before_cells if was_in_battle else g._prebattle.copy()
            anim_start_pending = before_pending if was_in_battle else np.zeros(defs.N_CELLS, dtype=np.int8)
            self._redraw_hands()
            self._start_battle_animation(anim_start_cells, anim_start_pending, g._log[:g._log_count].copy())
            return

        self._refresh_game_ui()
        self._schedule_bot_if_needed()

    def _schedule_bot_if_needed(self) -> None:
        g = self.game
        if g is None or g.done or self.bot_thinking or self.bot_paused or self._anim_active:
            return

        # In Manual/Sandbox mode, NEVER start a new AI turn until the user picks & locks the draw!
        if self.sandbox_mode and self._pending_draw is not None:
            pd = self._pending_draw
            if pd.get("is_ai") or self.var_sandbox_ask_human_draw.get():
                if not self._draw_dialog_open:
                    self.after(60, lambda info=dict(pd): self._open_draw_picker_dialog(info) if self._pending_draw is not None else None)
                return

        bot = self.controllers.get(g.current_player)
        if bot is None:
            return

        if self.sandbox_mode:
            is_substage = (int(g.state[defs.META_BATTLE_INIT]) >= 0) or (g.stage in MID_TURN_SUBSTAGES)
            if not is_substage and not self._ai_turn_locked:
                # Safety guard: wait for user draw confirmation & lock
                return

        delay_ms = 180 if (self.controllers[1] is not None and self.controllers[2] is not None) else 120
        self._bot_job = self.after(delay_ms, self._run_bot_turn_async)

    def _run_bot_turn_async(self) -> None:
        self._bot_job = None
        g = self.game
        if g is None or g.done or self.bot_paused or self._anim_active:
            return
        cur = g.current_player
        bot = self.controllers.get(cur)
        if bot is None:
            return
        if self.sandbox_mode:
            is_substage = (int(g.state[defs.META_BATTLE_INIT]) >= 0) or (g.stage in MID_TURN_SUBSTAGES)
            if not is_substage and not self._ai_turn_locked:
                return

        self.bot_thinking = True
        epoch = self._state_epoch
        # Always pass a blind-judge masked copy of state so bot never sees hidden draw order!
        obs = mask_hidden_state(g.state, self.rng)
        seed = int(self.rng.integers(1, 2**31 - 1))

        def _worker():
            local_rng = np.random.default_rng(seed)
            act = bot.select_action(obs, local_rng)
            self.after(0, lambda: self._finish_bot_turn(act, cur, bot.name, epoch))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_bot_turn(self, act: np.ndarray, expected_player: int, bot_name: str, epoch: int) -> None:
        if epoch != self._state_epoch:
            # Stale worker from before Undo / Reset -> discard cleanly!
            return
        self.bot_thinking = False
        g = self.game
        if g is None or g.done or g.current_player != expected_player:
            return
        self._apply_action(act, actor_tag=f"P{expected_player}({bot_name})")


def main() -> None:
    app = NeuroshimaGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
