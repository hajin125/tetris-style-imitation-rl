"""Bitboard-accelerated TETR.IO Season 2 board, SRS+ BFS MoveGen, and schema-v3 encoder.

Matches engine.board / engine.movegen / engine.srs_plus / engine.damage bit-for-bit
while avoiding 40x10 Python nested-list cloning during BFS and afterstate scoring.
"""
from collections import deque
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
import numpy as np

from engine.damage import calculate_attack, update_b2b_and_combo
from engine.pieces import PieceType, SPAWN_COORDS, TETROMINO_BLOCKS
from engine.rules import GameRules
from engine.srs_plus import get_kick_table

FULL_ROW = 0x3FF  # 10 bits set (columns 0..9)
BOARD_W = 10
BOARD_H = 40

# Exact TETR.IO Season 2 Tetra League rules verified from 5han's .ttrm replays
SEASON2_LEAGUE_RULES = GameRules(
    spinbonuses="all-mini+",
    combo_mode="multiplier",
    b2b_mode="charging",
    allclear_garbage=5,
    allclear_b2b=1,
    allclear_b2b_sends=True,
    allclear_b2b_dupes=False,
    b2bcharge_at=4,
    b2bcharge_base=3,
    garbagespecialbonus=True,
    allow180=True,
    clutch=True,
    garbagecap=8,
    garbageblocking="combo blocking",
    openerphase=14,
    garbageare=5.0,
    garbagearebump=12.0,
    garbagespeed=20.0,
    garbagemultiplier=1.0,
    cancelmultiplier=1.0,
)

# Precomputed bitmask geometry per (piece: 0..6, rot: 0..3)
_MIN_X = [[0] * 4 for _ in range(7)]
_MAX_X = [[0] * 4 for _ in range(7)]
_MIN_Y = [[0] * 4 for _ in range(7)]
_MAX_Y = [[0] * 4 for _ in range(7)]
_PHYS_DX = [[0] * 4 for _ in range(7)]
# _ROW_MASKS[piece][rot][x - min_x] -> tuple of (dy, 10-bit row mask)
_ROW_MASKS: List[List[List[Tuple[Tuple[int, int], ...]]]] = [[[] for _ in range(4)] for _ in range(7)]
# _COL_TOP_DY[piece][rot][x - min_x] -> tuple of (col_x, max_dy_plus_1)
_COL_TOP_DY: List[List[List[Tuple[Tuple[int, int], ...]]]] = [[[] for _ in range(4)] for _ in range(7)]
# _BLOCKS[piece][rot] -> tuple of (dx, dy)
_BLOCKS: List[List[Tuple[Tuple[int, int], ...]]] = [[() for _ in range(4)] for _ in range(7)]
# _KICKS[piece][from_rot][to_rot] -> tuple of (kx, ky)
_KICKS: List[List[List[Tuple[Tuple[int, int], ...]]]] = [[[() for _ in range(4)] for _ in range(4)] for _ in range(7)]
_SPAWN = [(0, 0)] * 7
# Bitmask-to-column lookup (10 columns)
_COL_BITS = tuple(1 << c for c in range(BOARD_W))


def _init_tables():
    for p in range(7):
        pt = PieceType(p)
        _SPAWN[p] = SPAWN_COORDS[pt]
        for r in range(4):
            blks = tuple(TETROMINO_BLOCKS[pt][r])
            _BLOCKS[p][r] = blks
            dxs = [dx for dx, _ in blks]
            dys = [dy for _, dy in blks]
            min_dx, max_dx = min(dxs), max(dxs)
            min_dy, max_dy = min(dys), max(dys)
            min_x = -min_dx
            max_x = BOARD_W - 1 - max_dx
            _MIN_X[p][r] = min_x
            _MAX_X[p][r] = max_x
            _MIN_Y[p][r] = -min_dy
            _MAX_Y[p][r] = BOARD_H - 1 - max_dy
            _PHYS_DX[p][r] = min_dx

            masks_by_x = []
            cols_by_x = []
            for x in range(min_x, max_x + 1):
                by_dy = {}
                by_col = {}
                for dx, dy in blks:
                    bx = x + dx
                    by_dy[dy] = by_dy.get(dy, 0) | (1 << bx)
                    if bx not in by_col or dy + 1 > by_col[bx]:
                        by_col[bx] = dy + 1
                masks_by_x.append(tuple(sorted(by_dy.items())))
                cols_by_x.append(tuple(by_col.items()))
            _ROW_MASKS[p][r] = masks_by_x
            _COL_TOP_DY[p][r] = cols_by_x

            for nr in range(4):
                if nr != r:
                    _KICKS[p][r][nr] = tuple(get_kick_table(pt, r, nr))


_init_tables()

# Lookup table for fast 10-bit row -> float32/uint8 array (1024 x 10)
_ROW_TO_ARR = np.zeros((1024, BOARD_W), dtype=np.uint8)
for _v in range(1024):
    for _c in range(BOARD_W):
        if _v & (1 << _c):
            _ROW_TO_ARR[_v, _c] = 1


@dataclass(slots=True)
class FastCandidate:
    piece: int
    rot: int
    x: int
    y: int
    phys_x: int
    hold_used: bool
    lines_cleared: int
    tspin_type: Optional[str]
    is_pc: bool
    attack_sent: int
    surge_attack: int
    garbage_cleared: int
    board_height: float
    holes: float
    bumpiness: float
    col_deltas: Tuple[float, ...]
    next_combo: int
    next_b2b: int
    last_rotation: bool
    last_kick: int

    @property
    def total_attack(self) -> int:
        return self.attack_sent + self.surge_attack


class FastBoard:
    """10x40 bitboard with 10-bit integer rows, per-row garbage flags, and 10-bit garbage cell masks."""

    __slots__ = ("rows", "gb_rows", "gb_cells")

    def __init__(
        self,
        rows: Optional[List[int]] = None,
        gb_rows: Optional[List[int]] = None,
        gb_cells: Optional[List[int]] = None,
    ):
        if rows is None:
            self.rows = [0] * BOARD_H
            self.gb_rows = [0] * BOARD_H
            self.gb_cells = [0] * BOARD_H
        else:
            self.rows = list(rows)
            self.gb_rows = list(gb_rows) if gb_rows is not None else [0] * BOARD_H
            if gb_cells is not None:
                self.gb_cells = list(gb_cells)
            else:
                self.gb_cells = [r if g else 0 for r, g in zip(self.rows, self.gb_rows)]

    @classmethod
    def from_grid(cls, grid: List[List[int]]) -> "FastBoard":
        rows = [0] * BOARD_H
        gb_rows = [0] * BOARD_H
        gb_cells = [0] * BOARD_H
        for y in range(BOARD_H):
            row = grid[y]
            mask = 0
            gb = 0
            gbc = 0
            for x in range(BOARD_W):
                c = row[x]
                if c:
                    mask |= 1 << x
                    if c == 8:
                        gb = 1
                        gbc |= 1 << x
            rows[y] = mask
            gb_rows[y] = gb
            gb_cells[y] = gbc
        return cls(rows, gb_rows, gb_cells)

    def clone(self) -> "FastBoard":
        return FastBoard(self.rows[:], self.gb_rows[:], self.gb_cells[:])

    def to_occupancy_array(self) -> np.ndarray:
        """Return (1, 40, 10) uint8 occupancy array matching dataset.encode_sample."""
        return _ROW_TO_ARR[self.rows][None]

    def to_garbage_array(self) -> np.ndarray:
        """Return (1, 40, 10) uint8 mask of exact garbage cells (cell == 8)."""
        return _ROW_TO_ARR[self.gb_cells][None]

    def garbage_row_count(self) -> int:
        return sum(self.gb_rows)

    def to_grid(self) -> List[List[int]]:
        """Convert to 40x10 integer list grid for web viewer or TetrisBoard interop."""
        grid = []
        for y in range(BOARD_H):
            m = self.rows[y]
            val = 8 if self.gb_rows[y] else 1
            grid.append([val if (m & (1 << x)) else 0 for x in range(BOARD_W)])
        return grid

    def column_heights(self) -> List[int]:
        rows = self.rows
        heights = [0] * BOARD_W
        remaining = FULL_ROW
        for y in range(BOARD_H - 1, -1, -1):
            r = rows[y]
            if r:
                hit = r & remaining
                if hit:
                    h = y + 1
                    for c in range(BOARD_W):
                        if hit & (1 << c):
                            heights[c] = h
                    remaining &= ~hit
                    if not remaining:
                        break
        return heights

    def max_height(self) -> int:
        rows = self.rows
        for y in range(BOARD_H - 1, -1, -1):
            if rows[y]:
                return y + 1
        return 0

    def holes_count(self) -> int:
        rows = self.rows
        top = self.max_height()
        above = 0
        holes = 0
        for y in range(top - 1, -1, -1):
            r = rows[y]
            holes += (above & ~r).bit_count()
            above |= r
        return holes

    def well_column(self) -> Optional[int]:
        """Return unique lowest column index if stack max height >= 4, else None."""
        heights = self.column_heights()
        if max(heights) < 4:
            return None
        mn = min(heights)
        idx = -1
        for c, h in enumerate(heights):
            if h == mn:
                if idx != -1:
                    return None
                idx = c
        return idx

    def push_garbage(self, amt: int, hole_x: int) -> bool:
        """Push garbage lines from bottom. Returns False on top-out overflow."""
        if amt <= 0:
            return True
        if amt > BOARD_H:
            return False
        rows = self.rows
        for y in range(BOARD_H - amt, BOARD_H):
            if rows[y]:
                return False
        gb_mask = FULL_ROW ^ (1 << hole_x)
        self.rows = [gb_mask] * amt + rows[: BOARD_H - amt]
        self.gb_rows = [1] * amt + self.gb_rows[: BOARD_H - amt]
        self.gb_cells = [gb_mask] * amt + self.gb_cells[: BOARD_H - amt]
        return True

    def lock_candidate(self, cand: FastCandidate) -> Tuple[int, bool]:
        """Apply a verified FastCandidate directly to this board in place.

        Returns (lines_cleared, is_lock_out_without_clutch).
        """
        p, r, x, y = cand.piece, cand.rot, cand.x, cand.y
        masks = _ROW_MASKS[p][r][x - _MIN_X[p][r]]
        rows = self.rows
        gb_rows = self.gb_rows
        gb_cells = self.gb_cells
        full_any = False
        for dy, m in masks:
            ry = y + dy
            nr = rows[ry] | m
            rows[ry] = nr
            if nr == FULL_ROW:
                full_any = True

        cleared = 0
        if full_any:
            new_rows = []
            new_gb = []
            new_gbc = []
            for ry in range(BOARD_H):
                if rows[ry] == FULL_ROW:
                    cleared += 1
                else:
                    new_rows.append(rows[ry])
                    new_gb.append(gb_rows[ry])
                    new_gbc.append(gb_cells[ry])
            if cleared:
                new_rows.extend([0] * cleared)
                new_gb.extend([0] * cleared)
                new_gbc.extend([0] * cleared)
            self.rows = new_rows
            self.gb_rows = new_gb
            self.gb_cells = new_gbc

        # Lock-out: all 4 blocks at y >= 20
        all_above_20 = (y - _MIN_Y[p][r]) >= 20
        return cleared, all_above_20


def _is_valid(rows: List[int], p: int, r: int, x: int, y: int) -> bool:
    if x < _MIN_X[p][r] or x > _MAX_X[p][r] or y < _MIN_Y[p][r] or y > _MAX_Y[p][r]:
        return False
    for dy, m in _ROW_MASKS[p][r][x - _MIN_X[p][r]]:
        if rows[y + dy] & m:
            return False
    return True


def _spawn_pos(rows: List[int], p: int, can_clutch: bool, clutch_rule: bool) -> Optional[Tuple[int, int]]:
    if p == 7:
        return None
    x, y = _SPAWN[p]
    if can_clutch and clutch_rule:
        while not _is_valid(rows, p, 0, x, y) and y < 36:
            y += 1
    return (x, y) if _is_valid(rows, p, 0, x, y) else None


def _check_tspin(rows: List[int], x: int, y: int, rot: int, kick_idx: int) -> Optional[str]:
    cx = x + 1
    cy = y + 1
    # 4 corners: tl, tr, bl, br
    tl = 1 if (cx - 1 < 0 or cy + 1 < 0 or (cy + 1 < BOARD_H and (rows[cy + 1] & (1 << (cx - 1))))) else 0
    tr = 1 if (cx + 1 >= BOARD_W or cy + 1 < 0 or (cy + 1 < BOARD_H and (rows[cy + 1] & (1 << (cx + 1))))) else 0
    bl = 1 if (cx - 1 < 0 or cy - 1 < 0 or (cy - 1 < BOARD_H and (rows[cy - 1] & (1 << (cx - 1))))) else 0
    br = 1 if (cx + 1 >= BOARD_W or cy - 1 < 0 or (cy - 1 < BOARD_H and (rows[cy - 1] & (1 << (cx + 1))))) else 0
    if tl + tr + bl + br < 3:
        return None
    if rot == 0:
        front = tl + tr
    elif rot == 1:
        front = tr + br
    elif rot == 2:
        front = bl + br
    else:
        front = tl + bl
    if front == 2 or kick_idx == 4:
        return "full"
    return "mini"


def _check_spin(rows: List[int], p: int, x: int, y: int, rot: int,
                last_rot: bool, kick_idx: int, spinbonuses: str) -> Optional[str]:
    if not last_rot or spinbonuses == "none":
        return None
    if p == 2:  # PieceType.T
        ts = _check_tspin(rows, x, y, rot, kick_idx)
        if ts:
            return "mini" if spinbonuses == "mini-only" else ts
        if spinbonuses in ("all", "all-mini"):
            return None
    if spinbonuses == "stupid":
        return "full"
    if spinbonuses in ("all-mini", "all-mini+", "all+", "T-spins+", "mini-only", "all"):
        if spinbonuses == "T-spins+" and p != 2:
            return None
        if (not _is_valid(rows, p, rot, x - 1, y)
                and not _is_valid(rows, p, rot, x + 1, y)
                and not _is_valid(rows, p, rot, x, y + 1)
                and not _is_valid(rows, p, rot, x, y - 1)):
            return "full" if (spinbonuses == "all" or (spinbonuses == "all+" and p != 2)) else "mini"
    return None


def _eval_afterstate(
    rows: List[int],
    gb_rows: List[int],
    base_heights: List[int],
    base_max_h: int,
    p: int,
    rot: int,
    x: int,
    y: int,
    hold_used: bool,
    spin: Optional[str],
    last_rot: bool,
    kick: int,
    current_b2b: int,
    current_combo: int,
    rules: GameRules,
) -> FastCandidate:
    min_x = _MIN_X[p][rot]
    masks = _ROW_MASKS[p][rot][x - min_x]
    new_rows = rows[:]
    cleared_indices = []
    for dy, m in masks:
        ry = y + dy
        nr = new_rows[ry] | m
        new_rows[ry] = nr
        if nr == FULL_ROW:
            cleared_indices.append(ry)

    lines_cleared = len(cleared_indices)
    garbage_cleared = 0
    if lines_cleared:
        cleared_set = set(cleared_indices)
        for ry in cleared_indices:
            garbage_cleared += gb_rows[ry]
        compact = [new_rows[ry] for ry in range(BOARD_H) if ry not in cleared_set]
        compact.extend([0] * lines_cleared)
        new_rows = compact
        # Recompute heights & top
        col_heights = [0] * BOARD_W
        rem = FULL_ROW
        top = 0
        for ry in range(min(BOARD_H - 1, max(base_max_h, y + 4)), -1, -1):
            rv = new_rows[ry]
            if rv:
                if top == 0:
                    top = ry + 1
                hit = rv & rem
                if hit:
                    h = ry + 1
                    for c in range(BOARD_W):
                        if hit & (1 << c):
                            col_heights[c] = h
                    rem &= ~hit
                    if not rem:
                        break
        is_pc = top == 0
        next_b2b, next_combo = update_b2b_and_combo(
            lines_cleared, spin, current_b2b, current_combo,
            is_pc, rules.allclear_b2b, rules.allclear_b2b_dupes,
        )
        b2b_send = rules.allclear_b2b_sends or not (
            is_pc and rules.allclear_b2b and next_b2b - current_b2b == rules.allclear_b2b
        )
        special_bonus = (
            rules.garbagespecialbonus
            and garbage_cleared > 0
            and (lines_cleared >= 4 or spin is not None)
        )
        attack_sent = calculate_attack(
            lines_cleared=lines_cleared,
            tspin_type=spin,
            combo=max(0, next_combo),
            b2b_streak=next_b2b,
            is_perfect_clear=is_pc,
            combo_mode=rules.combo_mode,
            b2b_mode=rules.b2b_mode,
            allclear_garbage=rules.allclear_garbage,
            multiplier=rules.garbagemultiplier,
            b2b_send=b2b_send,
            special_bonus=special_bonus,
        )
        surge = 0
        if rules.b2b_mode == "charging" and next_b2b == 0 and current_b2b > rules.b2bcharge_at:
            surge = math.floor((current_b2b - rules.b2bcharge_at + rules.b2bcharge_base) * rules.garbagemultiplier)
    else:
        col_heights = base_heights[:]
        top = base_max_h
        for cx, dy_top in _COL_TOP_DY[p][rot][x - min_x]:
            nh = y + dy_top
            if nh > col_heights[cx]:
                col_heights[cx] = nh
                if nh > top:
                    top = nh
        is_pc = False
        next_b2b = current_b2b
        next_combo = -1
        attack_sent = 0
        surge = 0

    # Bitwise hole count in O(top)
    above = 0
    holes = 0
    for ry in range(top - 1, -1, -1):
        rv = new_rows[ry]
        holes += (above & ~rv).bit_count()
        above |= rv

    bump = 0
    for c in range(BOARD_W - 1):
        diff = col_heights[c] - col_heights[c + 1]
        bump += diff if diff >= 0 else -diff

    col_deltas = tuple(float(col_heights[c] - base_heights[c]) for c in range(BOARD_W))
    return FastCandidate(
        piece=p,
        rot=rot,
        x=x,
        y=y,
        phys_x=x + _PHYS_DX[p][rot],
        hold_used=hold_used,
        lines_cleared=lines_cleared,
        tspin_type=spin,
        is_pc=is_pc,
        attack_sent=attack_sent,
        surge_attack=surge,
        garbage_cleared=garbage_cleared,
        board_height=float(top),
        holes=float(holes),
        bumpiness=float(bump),
        col_deltas=col_deltas,
        next_combo=next_combo,
        next_b2b=next_b2b,
        last_rotation=last_rot,
        last_kick=kick,
    )


def fast_generate_reachable(
    board: FastBoard,
    piece: int,
    hold_used: bool = False,
    current_b2b: int = 0,
    current_combo: int = -1,
    rules: GameRules = SEASON2_LEAGUE_RULES,
    can_clutch: bool = False,
    base_heights: Optional[List[int]] = None,
    base_max_h: Optional[int] = None,
) -> List[FastCandidate]:
    if piece == 7:
        return []
    rows = board.rows
    spawn = _spawn_pos(rows, piece, can_clutch, rules.clutch)
    if spawn is None:
        return []
    if base_heights is None:
        base_heights = board.column_heights()
    if base_max_h is None:
        base_max_h = max(base_heights)

    sx, sy = spawn
    if sy > base_max_h + 4:
        sy = base_max_h + 4

    min_x_tbl = _MIN_X[piece]
    max_x_tbl = _MAX_X[piece]
    min_y_tbl = _MIN_Y[piece]
    max_y_tbl = _MAX_Y[piece]
    masks_tbl = _ROW_MASKS[piece]
    kicks_tbl = _KICKS[piece]
    allow180 = rules.allow180
    spinbonuses = rules.spinbonuses

    # Flat integer state encoding:
    # ((y * 16 + (x + 2)) << 4) | (rot << 2) | (last_rot << 1) | kick4
    start_key = ((sy * 16 + (sx + 2)) << 4)
    queue = deque([(sx, sy, 0, False, 0)])
    visited = {start_key}
    resting = {}  # (rot, x, y, spin) -> (last_rot, kick)
    rot_diffs = (1, 3, 2) if allow180 else (1, 3)

    while queue:
        x, y, rot, last_rot, kick = queue.popleft()
        mx = min_x_tbl[rot]
        Mx = max_x_tbl[rot]
        my = min_y_tbl[rot]
        My = max_y_tbl[rot]
        rm = masks_tbl[rot][x - mx]

        # Check drop (y - 1)
        can_drop = y - 1 >= my
        if can_drop:
            ny = y - 1
            for dy, m in rm:
                if rows[ny + dy] & m:
                    can_drop = False
                    break

        if not can_drop:
            spin = _check_spin(rows, piece, x, y, rot, last_rot, kick, spinbonuses)
            rkey = (rot, x, y, spin)
            if rkey not in resting:
                resting[rkey] = (last_rot, kick)
        else:
            ny = y - 1
            nkey = ((ny * 16 + (x + 2)) << 4) | (rot << 2)
            if nkey not in visited:
                visited.add(nkey)
                queue.append((x, ny, rot, False, 0))

        # Left / Right
        lx = x - 1
        if lx >= mx:
            ok = True
            for dy, m in masks_tbl[rot][lx - mx]:
                if rows[y + dy] & m:
                    ok = False
                    break
            if ok:
                nkey = ((y * 16 + (lx + 2)) << 4) | (rot << 2)
                if nkey not in visited:
                    visited.add(nkey)
                    queue.append((lx, y, rot, False, 0))

        rx = x + 1
        if rx <= Mx:
            ok = True
            for dy, m in masks_tbl[rot][rx - mx]:
                if rows[y + dy] & m:
                    ok = False
                    break
            if ok:
                nkey = ((y * 16 + (rx + 2)) << 4) | (rot << 2)
                if nkey not in visited:
                    visited.add(nkey)
                    queue.append((rx, y, rot, False, 0))

        # Rotations (O-piece is rotationally invariant for moves; still check kicks to match engine parity)
        if piece != 1:  # non-O pieces
            for diff in rot_diffs:
                nr = (rot + diff) & 3
                nmx = min_x_tbl[nr]
                nMx = max_x_tbl[nr]
                nmy = min_y_tbl[nr]
                nMy = max_y_tbl[nr]
                nmasks_rot = masks_tbl[nr]
                for ki, (kx, ky) in enumerate(kicks_tbl[rot][nr]):
                    nx = x + kx
                    ny = y + ky
                    if nmx <= nx <= nMx and nmy <= ny <= nMy:
                        ok = True
                        for dy, m in nmasks_rot[nx - nmx]:
                            if rows[ny + dy] & m:
                                ok = False
                                break
                        if ok:
                            k4 = 1 if ki == 4 else 0
                            nkey = ((ny * 16 + (nx + 2)) << 4) | (nr << 2) | 2 | k4
                            if nkey not in visited:
                                visited.add(nkey)
                                queue.append((nx, ny, nr, True, 4 if k4 else 0))
                            break
        else:
            # O-piece: match engine.movegen exact resting rotations if immobile/spin rule needs it,
            # though O has 1 unique kick (0, 0) and identical occupancy across rot 0..3.
            for diff in rot_diffs:
                nr = (rot + diff) & 3
                nkey = ((y * 16 + (x + 2)) << 4) | (nr << 2) | 2
                if nkey not in visited:
                    visited.add(nkey)
                    queue.append((x, y, nr, True, 0))

    gb_rows = board.gb_rows
    return [
        _eval_afterstate(
            rows, gb_rows, base_heights, base_max_h,
            piece, rot, x, y, hold_used, spin, last_rot, kick,
            current_b2b, current_combo, rules,
        )
        for (rot, x, y, spin), (last_rot, kick) in resting.items()
    ]


def fast_generate_decision_candidates(
    board: FastBoard,
    current_piece: int,
    hold_piece: int = 7,
    next_queue: Tuple[int, ...] = (),
    current_b2b: int = 0,
    current_combo: int = -1,
    rules: GameRules = SEASON2_LEAGUE_RULES,
    can_hold: bool = True,
    can_clutch: bool = False,
) -> List[FastCandidate]:
    base_heights = board.column_heights()
    base_max_h = max(base_heights)
    result = fast_generate_reachable(
        board, int(current_piece), False, current_b2b, current_combo,
        rules, can_clutch=can_clutch, base_heights=base_heights, base_max_h=base_max_h,
    )
    if result and can_hold:
        held = int(hold_piece) if int(hold_piece) != 7 else (int(next_queue[0]) if next_queue else 7)
        if held != 7:
            result.extend(
                fast_generate_reachable(
                    board, held, True, current_b2b, current_combo,
                    rules, can_clutch=can_clutch, base_heights=base_heights, base_max_h=base_max_h,
                )
            )
    return result


_SPIN_VAL = {"full": 1.0, "mini": 0.5, None: 0.0}
_FEAT_NORM = np.asarray([4.0, 1.0, 1.0, 20.0, 20.0, 40.0, 400.0, 360.0], dtype=np.float32)


def encode_fast_decision(
    board: FastBoard,
    opp_board: FastBoard,
    current_piece: int,
    hold_piece: int,
    next_queue: List[int],
    history: List[Tuple[int, int, int, int]],
    incoming_garbage: float,
    garbage_timer_frames: float,
    combo: int,
    b2b: int,
    candidates: List[FastCandidate],
    *,
    include_v4: bool = False,
    piece_idx: int = 0,
    rem_bag_7bit: Optional[np.ndarray] = None,
    opp_b2b: int = 0,
    opp_pending: float = 0.0,
    ready_incoming: float = 0.0,
    total_sent_so_far: int = 0,
    rules: GameRules = SEASON2_LEAGUE_RULES,
) -> dict:
    """Encode a fast 1v1 decision directly to schema-v3 (or schema-v4 when include_v4=True) NumPy arrays."""
    k = len(candidates)
    hist_arr = np.zeros((4, 4), dtype=np.int64)
    hist_arr[:, 0] = 7
    steps = history[-4:]
    if steps:
        hist_arr[: len(steps)] = steps

    cand_piece = np.empty(k, dtype=np.int64)
    cand_rot = np.empty(k, dtype=np.int64)
    cand_x = np.empty(k, dtype=np.int64)
    cand_y = np.empty(k, dtype=np.float32)
    cand_hold = np.empty((k, 1), dtype=np.float32)
    cand_feat = np.empty((k, 8), dtype=np.float32)
    cand_deltas = np.empty((k, 10), dtype=np.float32)

    for i, c in enumerate(candidates):
        cand_piece[i] = c.piece
        cand_rot[i] = c.rot
        cand_x[i] = c.phys_x
        cand_y[i] = c.y
        cand_hold[i, 0] = 1.0 if c.hold_used else 0.0
        cand_feat[i, 0] = c.lines_cleared * 0.25
        cand_feat[i, 1] = _SPIN_VAL[c.tspin_type]
        cand_feat[i, 2] = 1.0 if c.next_b2b > 0 else 0.0
        cand_feat[i, 3] = (c.next_combo if c.next_combo > 0 else 0) * 0.05
        cand_feat[i, 4] = (c.attack_sent + c.surge_attack) * 0.05
        cand_feat[i, 5] = c.board_height * 0.025
        cand_feat[i, 6] = c.holes * 0.0025
        cand_feat[i, 7] = c.bumpiness / 360.0
        cand_deltas[i] = c.col_deltas

    cand_deltas *= 0.025  # / 40.0

    out = {
        "board": board.to_occupancy_array(),
        "opp_board": opp_board.to_occupancy_array(),
        "current_piece": np.int64(current_piece),
        "hold_piece": np.int64(hold_piece),
        "next_queue": np.asarray(next_queue[:5], dtype=np.int64),
        "history": hist_arr,
        "history_lengths": np.int64(len(steps)),
        "incoming_garbage": np.asarray([incoming_garbage / 40.0, garbage_timer_frames / 60.0], dtype=np.float32),
        "state_features": np.asarray([max(0, combo + 1) / 20.0, b2b / 20.0], dtype=np.float32),
        "cand_piece": cand_piece,
        "cand_rot": cand_rot,
        "cand_x": cand_x,
        "cand_y": cand_y,
        "cand_hold_used": cand_hold,
        "cand_features": cand_feat,
        "cand_col_deltas": cand_deltas,
        "target_idx": np.int64(-1),
    }
    if include_v4:
        from v4_features import compute_cand_v4_features, compute_remaining_bag_mask, compute_v4_context
        rem_mask = rem_bag_7bit if rem_bag_7bit is not None else compute_remaining_bag_mask([])
        out["board_garbage"] = board.to_garbage_array()
        out["opp_board_garbage"] = opp_board.to_garbage_array()
        out["v4_context"] = compute_v4_context(
            piece_count=piece_idx,
            rem_bag_7bit=rem_mask,
            b2b=b2b,
            incoming_garbage=incoming_garbage,
            garbage_timer_frames=garbage_timer_frames,
            opp_max_h=float(opp_board.max_height()),
            opp_garbage_h=float(opp_board.garbage_row_count()),
            opp_b2b=opp_b2b,
            opp_pending=opp_pending,
            rules=rules,
        )
        out["cand_v4_features"] = compute_cand_v4_features(
            candidates=candidates,
            current_b2b=b2b,
            before_max_h=float(board.max_height()),
            before_holes=float(board.holes_count()),
            incoming_garbage=incoming_garbage,
            ready_incoming=ready_incoming,
            piece_idx=piece_idx,
            total_sent_so_far=total_sent_so_far,
            rules=rules,
        )
    return out
