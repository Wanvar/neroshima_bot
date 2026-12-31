"""
nhex.defs: Engine v3 layout constants. Literals and arithmetic on literals only.

Supports full Neuroshima Hex 3.0 core mechanics (starting with Hegemony & Borgo):
  * Per-player army decks (35 tiles = 1 HQ + 34 draw pile)
  * Directional melee / ranged / piercing / net / shield / modules
  * Unified movement (Move token, Mobility, Transport), Push Back, Sniper, Grenade
  * Resumable battle state machine for Medic & Quartermaster choices
  * Mid-turn player switching (META_RETURN_PLAYER) for Push Back & enemy Medic

Rules
-----
* Imports nothing from the project (everything else may import this).
* Plain Python ints: numba freezes them at compile time, they cost nothing.
* Changing ANY value here changes LAYOUT_VERSION: clear __pycache__ for numba.
"""
from typing import NamedTuple

LAYOUT_VERSION = 5

# --------------------------------------------------------------------------- #
# board geometry (neighbor / ray / relation tables live in board.py)
# --------------------------------------------------------------------------- #
N_CELLS = 19
N_DIRS = 6                    # hex edges
N_ROTS = 6
MAX_RAY_LEN = 4               # longest straight line on radius-2 hex board
NEIGHBOR_NONE = -1            # "no cell in this direction"

# --------------------------------------------------------------------------- #
# attacks / initiative
# --------------------------------------------------------------------------- #
MAX_INITIATIVE = 7            # levels 0..7 (room for +init buffs up to 7)
ATTACKS_LEN = N_DIRS

# --------------------------------------------------------------------------- #
# owners & armies
# --------------------------------------------------------------------------- #
N_PLAYERS = 2
OWNER_NONE = 0
OWNER_P1 = 1
OWNER_P2 = 2
WINNER_DRAW = 3               # META_WINNER value (0 = game still running)

N_ARMIES = 4
ARMY_HEGEMONY = 0
ARMY_BORGO = 1
ARMY_MOLOCH = 2
ARMY_OUTPOST = 3

# --------------------------------------------------------------------------- #
# compact cell: (type, owner, rot, dmg, flags). Dead / empty cell = all zeros.
# --------------------------------------------------------------------------- #
COL_TYPE = 0
COL_OWNER = 1
COL_ROT = 2
COL_DMG = 3
COL_FLAGS = 4
CELL_BYTES = 5

# Per-cell dynamic bitflags stored in COL_FLAGS (raw 8-bit mask in int8):
#   Outside battle:
#     bit 0     : CFLAG_USED_MOBILITY (unit already used innate Mobility this turn)
#     bit 1     : CFLAG_USED_TRANSPORT (tile already used a Transport move this turn)
#   During battle (every battle ends the active turn, so all 8 bits clear at battle start & end):
#     bit 0     : CFLAG_ACT_SLOT0 (1st natural attack slot already used in this battle)
#     bit 1     : CFLAG_ACT_SLOT1 (2nd natural attack slot already used in this battle)
#     bit 2     : CFLAG_QM_DONE (Quartermaster conversion USED -> locked for rest of battle)
#     bit 3     : CFLAG_MEDIC_SAVED (pending damage reached 0 via Medic on current level, or exploding Clown)
#     bits 4..6 : CFLAG_QM_DIR_MASK (0 = none, 1..6 = QM dir 0..5, 7 = Clown explode OR non-Clown QM skip for current phase)
#     bit 7     : CFLAG_ACT_EXTRA (extra attack from Mother / Outpost HQ already used in this battle)
CFLAG_USED_MOBILITY = 1 << 0
CFLAG_ACT_SLOT0 = 1 << 0
CFLAG_ACTED_BATTLE = CFLAG_ACT_SLOT0
CFLAG_USED_TRANSPORT = 1 << 1
CFLAG_ACT_SLOT1 = 1 << 1
CFLAG_QM_DONE = 1 << 2
CFLAG_MEDIC_SAVED = 1 << 3
CFLAG_QM_DIR_SHIFT = 4
CFLAG_QM_DIR_MASK = 0x70
CFLAG_CLOWN_EXPLODE_RAW = 7
CFLAG_QM_SKIP_RAW = 7
CFLAG_ACT_EXTRA = 1 << 7
CFLAG_TURN_CLEAR_MASK = CFLAG_USED_MOBILITY | CFLAG_USED_TRANSPORT
CFLAG_BATTLE_CLEAR_MASK = 0xFF

# Per-battle bitflags in META_BATTLE_FLAGS (cleared at start of every initiative segment)
BFLAG_CLOWN_P1_DONE = 1 << 0
BFLAG_CLOWN_P2_DONE = 1 << 1

# --------------------------------------------------------------------------- #
# tiles (type ids and tables are in tiles.py; sizes are asserted there)
# --------------------------------------------------------------------------- #
T_NONE = 0                    # type 0 is always "empty"
N_TILE_TYPES = 65             # none + 6 tokens + 15 Heg + 11 Bor + 19 Mol + 13 Out
DECK_LEN = 34                 # tiles per player's draw pile (HQ is NOT in deck)

# --------------------------------------------------------------------------- #
# hand and draw schedule
# --------------------------------------------------------------------------- #
HAND_SIZE = 3

# Target hand size at the START of the turn.
# Turns 0, 1 : SETUP, each player holds their HQ.
# Turn 2     : first player draws to 1.
# Turn 3     : second player draws to 2.
# Turn 4+    : fill to 3.
DRAW_TARGET_BY_TURN = (0, 0, 1, 2, 3)

# --------------------------------------------------------------------------- #
# phases, stages & resumable-battle subphases
# --------------------------------------------------------------------------- #
PHASE_SETUP = 0
PHASE_PLAY = 1
PHASE_FINAL = 2
PHASE_OVERTIME = 3

FINAL_TURNS = 2
MAX_PLACEMENTS = 2

# Turn / sub-action stages (META_STAGE)
STAGE_DISCARD = 0             # holding 3 tiles -> must ACT_DISCARD(h)
STAGE_PLACE = 1               # main turn stage: PLACE / TOKEN / board MOVE / END
STAGE_SELECT_TARGET = 2       # Grenade / Sniper -> ACT_CELL(enemy_cell)
STAGE_MOVE_SRC = 3            # Move token -> ACT_CELL(own_cell)
STAGE_MOVE_DST = 4            # Move/Mobility/Transport -> ACT_MOVE(dst, rot)
STAGE_PUSH_SRC = 5            # Push Back -> ACT_CELL(own_pusher_cell)
STAGE_PUSH_ENEMY = 6          # Push Back -> ACT_CELL(adjacent_enemy_cell)
STAGE_PUSH_DST = 7            # Push Back (opponent decides!) -> ACT_CELL(dst)
STAGE_MEDIC_PICK = 8          # Mandatory Medic choice: ACT_CELL(medic)
STAGE_MEDIC_TARGET = 9        # Mandatory Medic target: ACT_CELL(wounded_ally)
STAGE_QM_CHOICE = 10          # Resumable battle: ACT_MOVE(unit, dir) or ACT_END
STAGE_MULLIGAN = 11           # All-tokens bad draw: ACT_DISCARD(0)=redraw or ACT_END=keep
STAGE_CLOWN_CHOICE = 12       # Resumable battle (Moloch Clown): ACT_SELECT(clown)=explode or ACT_END=normal
N_STAGES = 13

# Active token / ability context stored in META_ACTIVE_TOKEN
ATOK_NONE = 0
ATOK_BATTLE = 1
ATOK_MOVE = 2
ATOK_SNIPER = 3
ATOK_PUSH_BACK = 4
ATOK_GRENADE = 5
ATOK_BOARD_MOBILITY = 6
ATOK_BOARD_TRANSPORT = 7
ATOK_BOMB = 8
N_ATOKS = 9

# Battle trigger reason (META_BATTLE_REASON)
BREASON_NONE = 0
BREASON_TOKEN = 1             # Battle token -> ends turn after battle
BREASON_BOARD_FULL = 2        # 19/19 cells occupied -> ends turn after battle (NH 3.0 p. 5)
BREASON_FINAL = 3             # Final battle -> overtime on live HQ tie, else ends game
BREASON_OVERTIME = 4          # Extra overtime battle -> always ends game

# Resumable battle internal subphase (META_BATTLE_SUBPHASE)
BSUB_IDLE = 0
BSUB_CLOWN_P1 = 1
BSUB_CLOWN_P2 = 2
BSUB_QM_P1 = 3
BSUB_QM_P2 = 4
BSUB_HITS = 5
BSUB_MEDIC_P1 = 6
BSUB_MEDIC_P2 = 7
BSUB_DEATH = 8

# --------------------------------------------------------------------------- #
# flat state row: [ board | piles | pile_ptrs | hand_lens | pending_dmg | meta ]
# All fields are int8.
#
# Per-player pile:
#   [ consumed | hand_window | undrawn ]
# --------------------------------------------------------------------------- #
BOARD_OFF = 0
BOARD_LEN = N_CELLS * CELL_BYTES                  # 95

PILE_LEN = DECK_LEN + 1                           # 35 (HQ + 34 draw pile)
PILES_OFF = BOARD_OFF + BOARD_LEN                 # 95
PILES_LEN = N_PLAYERS * PILE_LEN                  # 70

PILE_PTR_OFF = PILES_OFF + PILES_LEN              # 165
PILE_PTR_LEN = N_PLAYERS                          # 2

HAND_LEN_OFF = PILE_PTR_OFF + PILE_PTR_LEN        # 167
HAND_LEN_LEN = N_PLAYERS                          # 2

PENDING_DMG_OFF = HAND_LEN_OFF + HAND_LEN_LEN     # 169
PENDING_DMG_LEN = N_CELLS                         # 19

META_OFF = PENDING_DMG_OFF + PENDING_DMG_LEN      # 188
META_PLAYER = META_OFF + 0                        # active decision maker (1..2)
META_TURN = META_OFF + 1                          # turn counter (0..127)
META_PHASE = META_OFF + 2                         # SETUP / PLAY / FINAL
META_FINAL_LEFT = META_OFF + 3                    # 2 -> 1 -> 0 in PHASE_FINAL
META_STAGE = META_OFF + 4                         # 0..10 (STAGE_*)
META_PLACEMENTS_LEFT = META_OFF + 5               # 0..2 actions from hand left
META_DONE = META_OFF + 6                          # 0 or 1
META_WINNER = META_OFF + 7                        # 0, OWNER_P1, OWNER_P2, WINNER_DRAW
META_ARMY_P1 = META_OFF + 8                       # ARMY_HEGEMONY / ARMY_BORGO
META_ARMY_P2 = META_OFF + 9                       # ARMY_HEGEMONY / ARMY_BORGO
META_RETURN_PLAYER = META_OFF + 10                # turn owner to resume after opp sub-step
META_ACTIVE_TOKEN = META_OFF + 11                 # ATOK_* currently resolving
META_SRC_CELL = META_OFF + 12                     # -1 or 0..18 (selected src/medic/pusher)
META_AUX_CELL = META_OFF + 13                     # -1 or 0..18 (pushed enemy / QM unit)
META_BATTLE_INIT = META_OFF + 14                  # -1 if no battle active, else 0..7
META_BATTLE_REASON = META_OFF + 15                # BREASON_*
META_BATTLE_SUBPHASE = META_OFF + 16              # BSUB_*
META_BATTLE_FLAGS = META_OFF + 17                 # reserved per-battle bitflags
META_LEN = 18

STATE_LEN = META_OFF + META_LEN                   # 206

# --------------------------------------------------------------------------- #
# action = ONE legal move, int8[ACTION_LEN]: [kind, hand_idx, cell, rot]  (-1 unused)
#   ACT_DISCARD : [0, hand_idx, -1,   -1 ]
#   ACT_PLACE   : [1, hand_idx, cell, rot]
#   ACT_TOKEN   : [2, hand_idx, -1,   -1 ]
#   ACT_END     : [3, -1,       -1,   -1 ]
#   ACT_SELECT  : [4, -1,       cell, -1 ]  (board move/target/src/push/medic)
#   ACT_MOVE    : [5, -1,       cell, rot]  (move dst+rot OR QM unit+dir)
# --------------------------------------------------------------------------- #
ACT_DISCARD = 0
ACT_PLACE = 1
ACT_TOKEN = 2
ACT_END = 3
ACT_SELECT = 4
ACT_MOVE = 5

ACTION_LEN = 4
ACT_KIND = 0
ACT_HAND = 1
ACT_CELL = 2
ACT_ROT = 3
ACT_NONE = -1

MAX_LEGAL_ACTIONS = 512       # worst case <= 3*19*6 + 19 + 3 + 1 = 365

# --------------------------------------------------------------------------- #
# battle log: int16[LOG_CAP, LOG_COLS]
#   hit (melee/ranged/piercing) : [EV_HIT*,  round, src_cell, dir,   dst_cell, dmg]
#   death                       : [EV_DEATH, round, cell,     owner, hp,       dmg]
#   medic save                  : [EV_MEDIC, round, medic,    owner, saved,    dmg_ignored]
# --------------------------------------------------------------------------- #
EV_HIT = 0
EV_DEATH = 1
EV_HIT_RANGED = 2
EV_HIT_PIERCING = 3
EV_MEDIC = 4
EV_EXPLOSION = 5
EV_BOMB = 6
LOG_COLS = 6
LOG_CAP = 2048


class Features(NamedTuple):
    ranged: bool = True
    piercing: bool = True
    corner: bool = False
    buffs: bool = True
    nets: bool = True
    shields: bool = True
    medic: bool = True
    quartermaster: bool = True


FEATURES = Features()

# --------------------------------------------------------------------------- #
# layout invariants
# --------------------------------------------------------------------------- #
assert N_CELLS < 127 and N_TILE_TYPES < 127 and PILE_LEN < 127
assert CELL_BYTES == max(COL_TYPE, COL_OWNER, COL_ROT, COL_DMG, COL_FLAGS) + 1

assert BOARD_OFF + BOARD_LEN == PILES_OFF
assert PILES_OFF + PILES_LEN == PILE_PTR_OFF
assert PILE_PTR_OFF + PILE_PTR_LEN == HAND_LEN_OFF
assert HAND_LEN_OFF + HAND_LEN_LEN == PENDING_DMG_OFF
assert PENDING_DMG_OFF + PENDING_DMG_LEN == META_OFF
assert META_OFF + META_LEN == STATE_LEN

assert PILE_LEN == DECK_LEN + 1
assert PILES_LEN == N_PLAYERS * PILE_LEN
assert max(
    META_PLAYER, META_TURN, META_PHASE, META_FINAL_LEFT,
    META_STAGE, META_PLACEMENTS_LEFT, META_DONE, META_WINNER,
    META_ARMY_P1, META_ARMY_P2, META_RETURN_PLAYER, META_ACTIVE_TOKEN,
    META_SRC_CELL, META_AUX_CELL, META_BATTLE_INIT, META_BATTLE_REASON,
    META_BATTLE_SUBPHASE, META_BATTLE_FLAGS,
) == STATE_LEN - 1

assert ACTION_LEN == max(ACT_KIND, ACT_HAND, ACT_CELL, ACT_ROT) + 1
assert MAX_LEGAL_ACTIONS >= HAND_SIZE * N_CELLS * N_ROTS + N_CELLS + HAND_SIZE + 1
assert MAX_INITIATIVE < 15
assert LOG_COLS == 6
assert DRAW_TARGET_BY_TURN[-1] == HAND_SIZE
