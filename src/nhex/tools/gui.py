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
from . import hex_draw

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

        # Big Start button
        tk.Button(
            left, text="▶  ROZPOCZNIJ GRĘ", bg="#238636", fg="#FFFFFF",
            activebackground="#2EA043", activeforeground="#FFFFFF",
            relief=tk.FLAT, font=("Segoe UI", 12, "bold"), pady=10,
            command=self._start_game_from_lobby,
        ).pack(fill=tk.X, padx=14, pady=(10, 14))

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
        self.board_canvas.bind("<Button-3>", lambda _e: self._rotate_preview(1))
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

        tk.Button(
            btn_grid, text="Nowa partia (te ustawienia)", bg="#22456B", fg="#FFFFFF", relief=tk.FLAT,
            font=("Segoe UI", 8), pady=4, command=self._start_game_from_lobby,
        ).grid(row=2, column=0, sticky="ew", padx=2, pady=2)

        tk.Button(
            btn_grid, text="← Wróć do Lobby", bg="#262E3F", fg=hex_draw.TEXT_MUTED, relief=tk.FLAT,
            font=("Segoe UI", 8), pady=4, command=lambda: self.notebook.select(self.tab_lobby),
        ).grid(row=2, column=1, sticky="ew", padx=2, pady=2)
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        # Battle animation controls
        anim_row = tk.Frame(side, bg=hex_draw.BG_PANEL)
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
        self._cancel_battle_animation()
        if self._bot_job is not None:
            self.after_cancel(self._bot_job)
            self._bot_job = None
        self.bot_thinking = False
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
        self.selected_hand_idx = None
        self.preview_rot = 0
        self.hover_cell = None

        self._clear_log()
        self._append_log(
            f"=== NOWA GRA (seed={seed}) ===\n"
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

        # Hover ghost preview for PLACE or MOVE_DST
        if not g.done and self._is_human_turn() and self.hover_cell is not None:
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
        if self.game is None or self.game.done or not self._is_human_turn():
            return
        self.preview_rot = (self.preview_rot + delta) % defs.N_ROTS
        self._redraw_hands()
        self._redraw_board()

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
        if g is None or g.done or not self._is_human_turn():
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
    # Action application & async bot stepping (with Blind Judge masking!)
    # ------------------------------------------------------------------ #
    def _apply_action(self, act: np.ndarray, actor_tag: str) -> None:
        g = self.game
        if g is None or g.done:
            return
        desc = g.format_action(act)
        turn_before = g.turn
        was_in_battle = int(g.state[defs.META_BATTLE_INIT]) >= 0
        before_cells = g.cells.copy()
        before_pending = g.state[defs.PENDING_DMG_OFF: defs.PENDING_DMG_OFF + defs.PENDING_DMG_LEN].copy()

        g.step(act, validate=True)
        self._append_log(f"T{turn_before:02d} {actor_tag}: {desc}\n")
        if g._log_count > 0:
            self._append_log("  --- BITWA ---\n")
            for line in g.battle_log().splitlines():
                self._append_log(f"  {line}\n")
        if g.done:
            self._append_log(
                f"=== KONIEC GRY: Winner=P{g.winner} | HQ HP P1={g.hq_hp(1)} vs P2={g.hq_hp(2)} ===\n"
            )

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
        bot = self.controllers.get(g.current_player)
        if bot is None:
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

        self.bot_thinking = True
        # Always pass a blind-judge masked copy of state so bot never sees hidden draw order!
        obs = mask_hidden_state(g.state, self.rng)
        seed = int(self.rng.integers(1, 2**31 - 1))

        def _worker():
            local_rng = np.random.default_rng(seed)
            act = bot.select_action(obs, local_rng)
            self.after(0, lambda: self._finish_bot_turn(act, cur, bot.name))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_bot_turn(self, act: np.ndarray, expected_player: int, bot_name: str) -> None:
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
