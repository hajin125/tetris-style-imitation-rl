"""Numba LLVM-compiled TETR.IO Season 2 Bitboard Engine + 5-6 Ply Beam Search (ZZZTOJ-grade speed).

Compiles exact SRS+ kicks (including 180-deg), All-Mini+ spin detection, Season 2 B2B Charging/Surge,
Combo Multiplier, Garbage Special Bonus, 32-feature afterstate evaluation, Zobrist state deduplication,
and Multi-Ply Beam Search directly to native x86-64 machine code (`@njit(nogil=True, cache=True)`).

Uses ONLY legal visible TETR.IO information (`current + hold + Next 5` = up to 6 plies lookahead).
"""
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numba as nb
import numpy as np

from rl_env.fast_board import (
    BOARD_H,
    BOARD_W,
    FULL_ROW,
    SEASON2_LEAGUE_RULES,
    FastBoard,
    FastCandidate,
    _KICKS,
    _MAX_X,
    _MAX_Y,
    _MIN_X,
    _MIN_Y,
    _PHYS_DX,
    _ROW_MASKS,
    _SPAWN,
)

# =============================================================================
# Precomputed Flat NumPy Lookup Tables (Zero Python Objects Inside @njit!)
# =============================================================================
NB_MIN_X = np.array(_MIN_X, dtype=np.int32)
NB_MAX_X = np.array(_MAX_X, dtype=np.int32)
NB_MIN_Y = np.array(_MIN_Y, dtype=np.int32)
NB_MAX_Y = np.array(_MAX_Y, dtype=np.int32)
NB_PHYS_DX = np.array(_PHYS_DX, dtype=np.int32)
NB_SPAWN = np.array(_SPAWN, dtype=np.int32)

# Row bitmasks per (piece:7, rot:4, x_off:10) -> up to 4 (dy, 10-bit mask)
NB_RM_LEN = np.zeros((7, 4, 10), dtype=np.int32)
NB_RM_DY = np.zeros((7, 4, 10, 4), dtype=np.int32)
NB_RM_BITS = np.zeros((7, 4, 10, 4), dtype=np.uint16)
for _p in range(7):
    for _r in range(4):
        for _xi, _mlist in enumerate(_ROW_MASKS[_p][_r]):
            NB_RM_LEN[_p, _r, _xi] = len(_mlist)
            for _k, (_dy, _bits) in enumerate(_mlist):
                NB_RM_DY[_p, _r, _xi, _k] = _dy
                NB_RM_BITS[_p, _r, _xi, _k] = _bits

# SRS+ kick tables per (piece:7, from_rot:4, to_rot:4) -> up to 6 kicks
NB_KICK_LEN = np.zeros((7, 4, 4), dtype=np.int32)
NB_KICK_X = np.zeros((7, 4, 4, 6), dtype=np.int32)
NB_KICK_Y = np.zeros((7, 4, 4, 6), dtype=np.int32)
for _p in range(7):
    for _r in range(4):
        for _nr in range(4):
            if _r != _nr:
                _kl = _KICKS[_p][_r][_nr]
                NB_KICK_LEN[_p, _r, _nr] = len(_kl)
                for _ki, (_kx, _ky) in enumerate(_kl):
                    NB_KICK_X[_p, _r, _nr, _ki] = _kx
                    NB_KICK_Y[_p, _r, _nr, _ki] = _ky

# 10-bit popcount LUT (1 L1 cache read!)
NB_POPCNT = np.array([bin(i).count("1") for i in range(1024)], dtype=np.int32)

# 64-bit Zobrist hash tables for fast beam deduplication
_zrng = np.random.default_rng(20261207)
NB_ZOBRIST_ROW = _zrng.integers(1, (1 << 63) - 1, size=(24, 1024), dtype=np.uint64)
NB_ZOBRIST_HELD = _zrng.integers(1, (1 << 63) - 1, size=(8,), dtype=np.uint64)
NB_ZOBRIST_B2B = _zrng.integers(1, (1 << 63) - 1, size=(16,), dtype=np.uint64)

FEATURE_NAMES_V2 = [
    # Board geometry & hygiene (15 — strictly de-aliased!)
    "max_h",                 # 0
    "danger_h_sq",           # 1
    "mean_h",                # 2
    "closed_holes",          # 3
    "open_overhangs",        # 4
    "covered_cells",         # 5
    "row_transitions",       # 6
    "col_transitions",       # 7
    "bumpiness",             # 8
    "bump_sq",               # 9
    "clean_well_depth",      # 10
    "extra_wells",           # 11
    "tspin_slot_count",      # 12
    "tsd_ready_with_t",      # 13
    "tst_overhang_2high",    # 14
    # Garbage access & downstack DSP (4)
    "gb_rows",               # 15
    "gb_blocking",           # 16
    "gb_hole_open",          # 17
    "garbage_cleared",       # 18  [ACTION]
    # Season 2 combat, B2B Surge & SRS+ All-Spin (10)
    "raw_attack",            # 19  [ACTION]
    "surge_attack",          # 20  [ACTION]
    "b2b_level",             # 21
    "b2b_surge_ready",       # 22
    "b2b_broke_early",       # 23  [ACTION]
    "tspin_full",            # 24  [ACTION]
    "allspin_mini",          # 25  [ACTION]
    "quad_clear",            # 26  [ACTION]
    "wasted_clean_clear",    # 27  [ACTION]
    "combo_len",             # 28  [ACTION]
    # Combat interaction & PC (3)
    "incoming_attack",       # 29  [ACTION]
    "danger_downstack",      # 30  [ACTION]
    "pc_clear",              # 31  [ACTION]
]
N_FEATURES_V2 = len(FEATURE_NAMES_V2)

# Spin codes: 0=none, 1=mini, 2=full


@nb.njit(nogil=True, cache=True)
def _nb_is_valid(rows, p, r, x, y, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits):
    mx = min_x[p, r]
    if x < mx or x > max_x[p, r] or y < min_y[p, r] or y > max_y[p, r]:
        return False
    xi = x - mx
    n = rm_len[p, r, xi]
    for k in range(n):
        if rows[y + rm_dy[p, r, xi, k]] & rm_bits[p, r, xi, k]:
            return False
    return True


@nb.njit(nogil=True, cache=True)
def _nb_check_spin(rows, p, x, y, rot, last_rot, kick4, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits):
    """Exact TETR.IO Season 2 `all-mini+` spin detector -> 0=none, 1=mini, 2=full."""
    if not last_rot:
        return 0
    if p == 2:  # PieceType.T
        cx = x + 1
        cy = y + 1
        tl = 1 if (cx - 1 < 0 or cy + 1 < 0 or (cy + 1 < 40 and (rows[cy + 1] & (1 << (cx - 1))))) else 0
        tr = 1 if (cx + 1 >= 10 or cy + 1 < 0 or (cy + 1 < 40 and (rows[cy + 1] & (1 << (cx + 1))))) else 0
        bl = 1 if (cx - 1 < 0 or cy - 1 < 0 or (cy - 1 < 40 and (rows[cy - 1] & (1 << (cx - 1))))) else 0
        br = 1 if (cx + 1 >= 10 or cy - 1 < 0 or (cy - 1 < 40 and (rows[cy - 1] & (1 << (cx + 1))))) else 0
        if tl + tr + bl + br >= 3:
            if rot == 0:
                front = tl + tr
            elif rot == 1:
                front = tr + br
            elif rot == 2:
                front = bl + br
            else:
                front = tl + bl
            if front == 2 or kick4 == 1:
                return 2
            return 1
    # All-Mini+ immobile check (works for T non-3-corner & S/Z/J/L/I/O!)
    if (
        not _nb_is_valid(rows, p, rot, x - 1, y, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits)
        and not _nb_is_valid(rows, p, rot, x + 1, y, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits)
        and not _nb_is_valid(rows, p, rot, x, y + 1, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits)
        and not _nb_is_valid(rows, p, rot, x, y - 1, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits)
    ):
        return 1
    return 0


@nb.njit(nogil=True, cache=True)
def _nb_calc_combat(lines, spin_code, current_b2b, current_combo, is_pc, gb_cleared, mult):
    """Exact TETR.IO Season 2 Tetra League attack, surge, next_b2b, next_combo."""
    if lines <= 0:
        return 0, 0, current_b2b, -1
    addition = 1 if (lines >= 4 or spin_code > 0) else 0
    if is_pc:
        # allclear_b2b=1, allclear_b2b_dupes=False -> max(addition, 1)
        if addition < 1:
            addition = 1
    next_b2b = (current_b2b + addition) if addition > 0 else 0
    next_combo = current_combo + 1

    # Base damage table
    if spin_code == 2:  # full T-Spin
        if lines == 1:
            dmg = 2.0
        elif lines == 2:
            dmg = 4.0
        elif lines == 3:
            dmg = 6.0
        elif lines == 4:
            dmg = 10.0
        else:
            dmg = 12.0 + (lines - 5)
    else:  # normal or mini
        if lines == 1:
            dmg = 0.0
        elif lines == 2:
            dmg = 1.0
        elif lines == 3:
            dmg = 2.0
        elif lines == 4:
            dmg = 4.0
        else:
            dmg = 5.0 + (lines - 5)

    # B2B charging bonus (+1 when next_b2b >= 2)
    if next_b2b > 1:
        dmg += 1.0

    # Multiplier combo
    if next_combo > 0:
        dmg = dmg * (1.0 + 0.25 * next_combo)
        if next_combo >= 2:
            c_floor = math.log1p(1.25 * next_combo)
            if c_floor > dmg:
                dmg = c_floor

    atk = int(math.floor(dmg * mult + 1e-9))
    # Garbage special bonus (+1 when clearing garbage with Quad or Spin)
    if gb_cleared > 0 and (lines >= 4 or spin_code > 0):
        atk += 1
    # Perfect Clear (allclear_garbage=5)
    if is_pc:
        atk += int(math.floor(5.0 * mult))

    # Season 2 B2B Surge release (b2bcharge_at=4, b2bcharge_base=3)
    surge = 0
    if next_b2b == 0 and current_b2b > 4:
        surge = int(math.floor((current_b2b - 4 + 3) * mult))

    return atk, surge, next_b2b, next_combo


@nb.njit(nogil=True, cache=True)
def _nb_gen_reachable_piece(
    rows,
    piece,
    can_clutch,
    out_rot,
    out_x,
    out_y,
    out_spin,
    min_x,
    max_x,
    min_y,
    max_y,
    spawn_tbl,
    rm_len,
    rm_dy,
    rm_bits,
    kick_len,
    kick_x,
    kick_y,
    visited,
    rest_seen,
    q_x,
    q_y,
    q_rot,
    q_lrot,
    q_k4,
):
    """Zero-allocation BFS generating all reachable resting placements for `piece`. Returns count."""
    if piece >= 7:
        return 0
    sx = spawn_tbl[piece, 0]
    sy = spawn_tbl[piece, 1]
    if can_clutch:
        while not _nb_is_valid(rows, piece, 0, sx, sy, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits) and sy < 36:
            sy += 1
    if not _nb_is_valid(rows, piece, 0, sx, sy, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits):
        return 0

    # Fast-drop spawn height to base_max_h + 4 (matches fast_board.py!)
    base_max_h = 0
    for ry in range(39, -1, -1):
        if rows[ry] != 0:
            base_max_h = ry + 1
            break
    if sy > base_max_h + 4:
        sy = base_max_h + 4

    visited[:] = 0
    rest_seen[:] = 0
    head = 0
    tail = 0
    skey = ((sy * 16 + (sx + 2)) << 4)
    visited[skey] = 1
    q_x[0] = sx
    q_y[0] = sy
    q_rot[0] = 0
    q_lrot[0] = 0
    q_k4[0] = 0
    tail = 1

    cnt = 0
    while head < tail:
        x = q_x[head]
        y = q_y[head]
        rot = q_rot[head]
        lrot = q_lrot[head]
        k4 = q_k4[head]
        head += 1

        mx = min_x[piece, rot]
        Mx = max_x[piece, rot]
        my = min_y[piece, rot]

        # Check drop (y - 1)
        can_drop = False
        if y - 1 >= my:
            xi = x - mx
            n = rm_len[piece, rot, xi]
            ok = True
            for k in range(n):
                if rows[y - 1 + rm_dy[piece, rot, xi, k]] & rm_bits[piece, rot, xi, k]:
                    ok = False
                    break
            can_drop = ok

        if not can_drop:
            spin = _nb_check_spin(rows, piece, x, y, rot, lrot == 1, k4, min_x, max_x, min_y, max_y, rm_len, rm_dy, rm_bits)
            # Deduplicate (rot, x, y, spin); for O-piece collapse symmetric rotations with identical spin
            r_eff = 0 if (piece == 1 and spin == 0) else rot
            rkey = ((y * 16 + (x + 2)) * 12) + r_eff * 3 + spin
            if rest_seen[rkey] == 0:
                rest_seen[rkey] = 1
                if cnt < len(out_rot):
                    out_rot[cnt] = rot
                    out_x[cnt] = x
                    out_y[cnt] = y
                    out_spin[cnt] = spin
                    cnt += 1
        else:
            ny = y - 1
            nkey = ((ny * 16 + (x + 2)) << 4) | (rot << 2)
            if visited[nkey] == 0:
                visited[nkey] = 1
                q_x[tail] = x
                q_y[tail] = ny
                q_rot[tail] = rot
                q_lrot[tail] = 0
                q_k4[tail] = 0
                tail += 1

        # Left
        lx = x - 1
        if lx >= mx:
            xi = lx - mx
            n = rm_len[piece, rot, xi]
            ok = True
            for k in range(n):
                if rows[y + rm_dy[piece, rot, xi, k]] & rm_bits[piece, rot, xi, k]:
                    ok = False
                    break
            if ok:
                nkey = ((y * 16 + (lx + 2)) << 4) | (rot << 2)
                if visited[nkey] == 0:
                    visited[nkey] = 1
                    q_x[tail] = lx
                    q_y[tail] = y
                    q_rot[tail] = rot
                    q_lrot[tail] = 0
                    q_k4[tail] = 0
                    tail += 1

        # Right
        rx = x + 1
        if rx <= Mx:
            xi = rx - mx
            n = rm_len[piece, rot, xi]
            ok = True
            for k in range(n):
                if rows[y + rm_dy[piece, rot, xi, k]] & rm_bits[piece, rot, xi, k]:
                    ok = False
                    break
            if ok:
                nkey = ((y * 16 + (rx + 2)) << 4) | (rot << 2)
                if visited[nkey] == 0:
                    visited[nkey] = 1
                    q_x[tail] = rx
                    q_y[tail] = y
                    q_rot[tail] = rot
                    q_lrot[tail] = 0
                    q_k4[tail] = 0
                    tail += 1

        # Rotations (CW, CCW, 180)
        if piece != 1:
            for d_idx in range(3):
                diff = 1 if d_idx == 0 else (3 if d_idx == 1 else 2)
                nr = (rot + diff) & 3
                nmx = min_x[piece, nr]
                nMx = max_x[piece, nr]
                nmy = min_y[piece, nr]
                nMy = max_y[piece, nr]
                nk = kick_len[piece, rot, nr]
                for ki in range(nk):
                    nx = x + kick_x[piece, rot, nr, ki]
                    ny = y + kick_y[piece, rot, nr, ki]
                    if nmx <= nx <= nMx and nmy <= ny <= nMy:
                        xi = nx - nmx
                        n = rm_len[piece, nr, xi]
                        ok = True
                        for k in range(n):
                            if rows[ny + rm_dy[piece, nr, xi, k]] & rm_bits[piece, nr, xi, k]:
                                ok = False
                                break
                        if ok:
                            nk4 = 1 if ki == 4 else 0
                            nkey = ((ny * 16 + (nx + 2)) << 4) | (nr << 2) | 2 | nk4
                            if visited[nkey] == 0:
                                visited[nkey] = 1
                                q_x[tail] = nx
                                q_y[tail] = ny
                                q_rot[tail] = nr
                                q_lrot[tail] = 1
                                q_k4[tail] = nk4
                                tail += 1
                            break
    return cnt


@nb.njit(nogil=True, cache=True)
def _nb_apply_and_score(
    rows_in,
    gb_in,
    rows_out,
    gb_out,
    piece,
    rot,
    x,
    y,
    spin_code,
    b2b_before,
    combo_before,
    inc_before,
    max_h_before,
    mult,
    has_t_soon,
    weights,
    min_x,
    min_y,
    rm_len,
    rm_dy,
    rm_bits,
    popcnt,
    z_row,
):
    """Apply move into (rows_out, gb_out), compute exact combat & (board_val, step_val, zhash, ...)."""
    for ry in range(40):
        rows_out[ry] = rows_in[ry]
        gb_out[ry] = gb_in[ry]

    xi = x - min_x[piece, rot]
    n = rm_len[piece, rot, xi]
    lines = 0
    gb_cleared = 0
    for k in range(n):
        ry = y + rm_dy[piece, rot, xi, k]
        nr = rows_out[ry] | rm_bits[piece, rot, xi, k]
        rows_out[ry] = nr
        if nr == 0x3FF:
            lines += 1

    # Compact cleared rows
    if lines > 0:
        dst = 0
        for ry in range(40):
            r = rows_out[ry]
            if r == 0x3FF:
                if gb_out[ry] != 0:
                    gb_cleared += 1
            else:
                rows_out[dst] = r
                gb_out[dst] = gb_out[ry]
                dst += 1
        for ry in range(dst, 40):
            rows_out[ry] = 0
            gb_out[ry] = 0

    all_above_20 = (y - min_y[piece, rot]) >= 20
    if all_above_20 and lines == 0:
        return -1e6, -1e6, np.uint64(0), 0, 0, b2b_before, -1, 0, 0, True

    # Find top row
    top = 0
    for ry in range(39, -1, -1):
        if rows_out[ry] != 0:
            top = ry + 1
            break
    is_pc = (lines > 0) and (top == 0)

    atk, surge, next_b2b, next_combo = _nb_calc_combat(
        lines, spin_code, b2b_before, combo_before, is_pc, gb_cleared, mult
    )

    # 1. Bitboard sweep for 15 geometry + 3 garbage features + Zobrist hash!
    col_h = np.zeros(10, dtype=np.int32)
    closed_holes = 0
    open_overhangs = 0
    covered = 0
    row_trans = 0
    col_trans = 0
    tspin_slots = 0
    tst_overhangs = 0
    zhash = np.uint64(0)

    if top > 0:
        roof = np.uint16(0)
        seen = np.uint16(0)
        holes_rows = np.zeros(40, dtype=np.uint16)
        for ry in range(top - 1, -1, -1):
            rm = rows_out[ry]
            if ry < 24:
                zhash ^= z_row[ry, rm]
            new_cols = rm & (~seen) & np.uint16(0x3FF)
            if new_cols != 0:
                seen |= new_cols
                hv = ry + 1
                for c in range(10):
                    if new_cols & (1 << c):
                        col_h[c] = hv
            hmask = roof & (~rm) & np.uint16(0x3FF)
            if hmask != 0:
                holes_rows[ry] = hmask
                empty = (~rm) & np.uint16(0x3FF)
                open_horiz = ((empty << 1) & np.uint16(0x3FF)) | (empty >> 1)
                oc = hmask & open_horiz
                ch_m = hmask & (~oc)
                open_overhangs += popcnt[oc]
                closed_holes += popcnt[ch_m]
            roof |= rm
            # Row transitions with walls filled (bit 0 = 1, bit 11 = 1)
            padded = (np.int32(rm) << 1) | 1 | 2048
            dx = (padded ^ (padded >> 1)) & 0x7FF
            row_trans += popcnt[dx & 0x3FF] + ((dx >> 10) & 1)

        hole_below = np.uint16(0)
        prev_r = np.uint16(0x3FF)
        for ry in range(top):
            rm = rows_out[ry]
            col_trans += popcnt[rm ^ prev_r]
            prev_r = rm
            if hole_below != 0:
                covered += popcnt[rm & hole_below]
            hm = holes_rows[ry]
            if hm != 0:
                hole_below |= hm
        col_trans += popcnt[prev_r]

        # Exact T-Spin Double pocket & 2-high TST overhang bitmask detectors!
        scan_hi = top - 1 if top - 1 < 18 else 18
        for ry in range(1, scan_hi):
            r_bot = rows_out[ry - 1]
            r_mid = rows_out[ry]
            r_top = rows_out[ry + 1]
            notch_bot = (~r_bot) & (r_bot >> 1) & (r_bot << 1) & np.uint16(0x1FE)
            if notch_bot != 0:
                empty_mid3 = (~r_mid) & ((~r_mid) >> 1) & ((~r_mid) << 1) & np.uint16(0x1FE)
                overhang_top = (~r_top) & ((r_top >> 1) ^ (r_top << 1)) & np.uint16(0x1FE)
                sm = notch_bot & empty_mid3 & overhang_top
                if sm != 0:
                    # Verify column x is open to sky above overhang
                    for c in range(1, 9):
                        if (sm & (1 << c)) and col_h[c] <= ry:
                            tspin_slots += 1
            # 2-high stacked overhang cavity (TST / STSD signal)
            if ry >= 2:
                hm_2 = holes_rows[ry] & holes_rows[ry - 1]
                if hm_2 != 0:
                    empty_2 = (~r_mid) & (~r_bot) & np.uint16(0x3FF)
                    oh2 = ((empty_2 << 1) & np.uint16(0x3FF)) | (empty_2 >> 1)
                    tst_overhangs += popcnt[hm_2 & oh2]

    max_h = float(top)
    dh = max_h - 10.0 if max_h > 10.0 else 0.0
    danger_h_sq = (dh * dh) / 25.0
    mean_h = 0.0
    for c in range(10):
        mean_h += col_h[c]
    mean_h *= 0.1

    bump = 0
    bump_sq = 0
    for c in range(9):
        d = col_h[c] - col_h[c + 1]
        ad = d if d >= 0 else -d
        bump += ad
        bump_sq += ad * ad

    # Single deepest well vs all extra jagged wells
    best_well = 0
    extra_wells = 0
    for c in range(10):
        lh = col_h[c - 1] if c > 0 else 24
        rh = col_h[c + 1] if c < 9 else 24
        side = lh if lh < rh else rh
        if side > col_h[c]:
            wd = side - col_h[c]
            if wd > best_well:
                if best_well > 0:
                    extra_wells += (best_well * (best_well + 1)) // 2
                best_well = wd
            else:
                extra_wells += (wd * (wd + 1)) // 2
    clean_well = best_well if best_well <= 8 else 8
    if best_well > 8:
        ov = best_well - 8
        extra_wells += (ov * (ov + 1)) // 2

    # Garbage access
    gb_rows = 0
    top_gb_y = -1
    for ry in range(top):
        if gb_out[ry] != 0:
            gb_rows += 1
            top_gb_y = ry
    gb_blocking = 0
    gb_hole_open = 0.0
    if top_gb_y >= 0:
        ghm = (~gb_out[top_gb_y]) & np.uint16(0x3FF)
        if ghm != 0:
            for ry in range(top_gb_y + 1, top):
                gb_blocking += popcnt[rows_out[ry] & ghm]
            if gb_blocking == 0:
                gb_hole_open = 1.0

    ts_capped = tspin_slots if tspin_slots <= 3 else 3
    tsd_ready = (float(ts_capped) / 3.0) if has_t_soon else 0.0
    tst_capped = tst_overhangs if tst_overhangs <= 4 else 4

    # Board-state value (indices 0..17, 21, 22)
    b2b_lvl = float(next_b2b if next_b2b <= 12 else 12)
    b2b_ready = 1.0 if next_b2b >= 4 else 0.0
    board_val = (
        weights[0] * (max_h / 20.0)
        + weights[1] * danger_h_sq
        + weights[2] * (mean_h / 20.0)
        + weights[3] * (closed_holes / 10.0)
        + weights[4] * (open_overhangs / 8.0)
        + weights[5] * (covered / 15.0)
        + weights[6] * (row_trans / 40.0)
        + weights[7] * (col_trans / 40.0)
        + weights[8] * (bump / 30.0)
        + weights[9] * (bump_sq / 100.0)
        + weights[10] * (clean_well / 8.0)
        + weights[11] * (extra_wells / 20.0)
        + weights[12] * (ts_capped / 3.0)
        + weights[13] * tsd_ready
        + weights[14] * (tst_capped / 4.0)
        + weights[15] * (gb_rows / 15.0)
        + weights[16] * (gb_blocking / 10.0)
        + weights[17] * gb_hole_open
        + weights[21] * (b2b_lvl / 8.0)
        + weights[22] * b2b_ready
    )

    # Action/step reward value (indices 18, 19, 20, 23..31) — accumulated across plies!
    raw_atk = float(atk + surge)
    b2b_broke = 1.0 if (b2b_before >= 1 and next_b2b == 0 and surge == 0) else 0.0
    tspin_full = 1.0 if spin_code == 2 else 0.0
    allspin_mini = 1.0 if spin_code == 1 else 0.0
    quad_clr = 1.0 if lines >= 4 else 0.0
    wasted_clean = 1.0 if (1 <= lines <= 3 and spin_code == 0 and gb_cleared == 0) else 0.0
    combo_len = float(next_combo if next_combo > 0 else 0)
    inc_cap = inc_before if inc_before <= 12.0 else 12.0
    inc_atk = raw_atk * inc_cap / 6.0
    danger_ds = float(gb_cleared) if (max_h_before >= 10 or inc_before >= 4.0) else 0.0
    pc_clr = 1.0 if is_pc else 0.0

    step_val = (
        weights[18] * (gb_cleared / 4.0)
        + weights[19] * (raw_atk / 6.0)
        + weights[20] * (float(surge) / 10.0)
        + weights[23] * b2b_broke
        + weights[24] * tspin_full
        + weights[25] * allspin_mini
        + weights[26] * quad_clr
        + weights[27] * wasted_clean
        + weights[28] * (combo_len / 6.0)
        + weights[29] * (inc_atk / 6.0)
        + weights[30] * (danger_ds / 4.0)
        + weights[31] * pc_clr
    )
    return board_val, step_val, zhash, atk, surge, next_b2b, next_combo, lines, gb_cleared, False


@nb.njit(nogil=True, cache=True)
def nb_beam_search_best_move(
    rows0,
    gb0,
    cur0,
    held0,
    next_q,
    b2b0,
    combo0,
    inc0,
    mult,
    can_clutch0,
    weights,
    depth,
    beam_w,
    step_gamma,
    min_x,
    max_x,
    min_y,
    max_y,
    spawn_tbl,
    rm_len,
    rm_dy,
    rm_bits,
    kick_len,
    kick_x,
    kick_y,
    popcnt,
    z_row,
    z_held,
    z_b2b,
):
    """Multi-ply (1..6 ply) LLVM Beam Search with Zobrist deduplication.

    Returns (best_piece, best_rot, best_x, best_y, best_hold_used, best_spin, best_score).
    """
    max_cands = 160
    # Scratch buffers for BFS
    visited = np.zeros(10240, dtype=np.uint8)
    rest_seen = np.zeros(7680, dtype=np.uint8)
    q_x = np.zeros(4096, dtype=np.int32)
    q_y = np.zeros(4096, dtype=np.int32)
    q_rot = np.zeros(4096, dtype=np.int32)
    q_lrot = np.zeros(4096, dtype=np.int32)
    q_k4 = np.zeros(4096, dtype=np.int32)

    out_rot = np.zeros(max_cands, dtype=np.int32)
    out_x = np.zeros(max_cands, dtype=np.int32)
    out_y = np.zeros(max_cands, dtype=np.int32)
    out_spin = np.zeros(max_cands, dtype=np.int32)

    tmp_rows = np.zeros(40, dtype=np.uint16)
    tmp_gb = np.zeros(40, dtype=np.uint16)

    # Beam double-buffers (max beam_w states per ply)
    cap_expand = beam_w * 110 + 160
    cur_rows = np.zeros((beam_w, 40), dtype=np.uint16)
    cur_gb = np.zeros((beam_w, 40), dtype=np.uint16)
    cur_held = np.zeros(beam_w, dtype=np.int32)
    cur_qidx = np.zeros(beam_w, dtype=np.int32)  # index into next_q for the piece to draw next
    cur_b2b = np.zeros(beam_w, dtype=np.int32)
    cur_combo = np.zeros(beam_w, dtype=np.int32)
    cur_inc = np.zeros(beam_w, dtype=np.float32)
    cur_cumr = np.zeros(beam_w, dtype=np.float32)
    cur_root = np.zeros(beam_w, dtype=np.int32)

    # Candidate expansion pool for sorting/deduping into next beam
    exp_rows = np.zeros((cap_expand, 40), dtype=np.uint16)
    exp_gb = np.zeros((cap_expand, 40), dtype=np.uint16)
    exp_held = np.zeros(cap_expand, dtype=np.int32)
    exp_qidx = np.zeros(cap_expand, dtype=np.int32)
    exp_b2b = np.zeros(cap_expand, dtype=np.int32)
    exp_combo = np.zeros(cap_expand, dtype=np.int32)
    exp_inc = np.zeros(cap_expand, dtype=np.float32)
    exp_cumr = np.zeros(cap_expand, dtype=np.float32)
    exp_score = np.zeros(cap_expand, dtype=np.float32)
    exp_root = np.zeros(cap_expand, dtype=np.int32)
    exp_hash = np.zeros(cap_expand, dtype=np.uint64)

    # Root move metadata (max 240 root moves across cur + hold)
    r_piece = np.zeros(240, dtype=np.int32)
    r_rot = np.zeros(240, dtype=np.int32)
    r_x = np.zeros(240, dtype=np.int32)
    r_y = np.zeros(240, dtype=np.int32)
    r_hold = np.zeros(240, dtype=np.int32)
    r_spin = np.zeros(240, dtype=np.int32)

    n_q = len(next_q)
    # Effective depth bounded by visible Current + Next 5 queue (up to 6 legal plies!)
    max_d = depth
    if max_d > n_q + 1:
        max_d = n_q + 1
    if max_d < 1:
        max_d = 1

    # --- PLY 1 (Root Expansion) ---
    max_h0 = 0
    for ry in range(39, -1, -1):
        if rows0[ry] != 0:
            max_h0 = ry + 1
            break

    n_root = 0
    n_exp = 0
    for hu in range(2):
        if hu == 0:
            p_play = cur0
            n_held = held0
            n_qidx = 0
        else:
            if held0 == cur0:
                continue
            if held0 == 7:
                if n_q < 1:
                    continue
                p_play = next_q[0]
                n_held = cur0
                n_qidx = 1
            else:
                p_play = held0
                n_held = cur0
                n_qidx = 0

        cnt = _nb_gen_reachable_piece(
            rows0, p_play, can_clutch0, out_rot, out_x, out_y, out_spin,
            min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits,
            kick_len, kick_x, kick_y, visited, rest_seen, q_x, q_y, q_rot, q_lrot, q_k4
        )
        # Check if T-piece is held or arriving in next 2 pieces
        has_t = (n_held == 2)
        if not has_t and n_qidx < n_q and next_q[n_qidx] == 2:
            has_t = True
        if not has_t and n_qidx + 1 < n_q and next_q[n_qidx + 1] == 2:
            has_t = True

        for i in range(cnt):
            if n_root >= 240 or n_exp >= cap_expand:
                break
            bval, sval, zh, atk, surge, nb2b, ncmb, lns, gbc, dead = _nb_apply_and_score(
                rows0, gb0, tmp_rows, tmp_gb, p_play, out_rot[i], out_x[i], out_y[i], out_spin[i],
                b2b0, combo0, inc0, max_h0, mult, has_t, weights,
                min_x, min_y, rm_len, rm_dy, rm_bits, popcnt, z_row
            )
            r_piece[n_root] = p_play
            r_rot[n_root] = out_rot[i]
            r_x[n_root] = out_x[i]
            r_y[n_root] = out_y[i]
            r_hold[n_root] = hu
            r_spin[n_root] = out_spin[i]

            if not dead:
                for ry in range(40):
                    exp_rows[n_exp, ry] = tmp_rows[ry]
                    exp_gb[n_exp, ry] = tmp_gb[ry]
                exp_held[n_exp] = n_held
                exp_qidx[n_exp] = n_qidx
                exp_b2b[n_exp] = nb2b
                exp_combo[n_exp] = ncmb
                ninc = inc0 - float(atk + surge)
                exp_inc[n_exp] = ninc if ninc > 0.0 else 0.0
                exp_cumr[n_exp] = sval
                exp_score[n_exp] = sval + bval
                exp_root[n_exp] = n_root
                b2b_k = nb2b if nb2b < 15 else 15
                exp_hash[n_exp] = zh ^ z_held[n_held] ^ z_b2b[b2b_k]
                n_exp += 1
            n_root += 1

    if n_root == 0:
        return -1, 0, 0, 0, 0, 0, -1e9
    if n_exp == 0:
        return r_piece[0], r_rot[0], r_x[0], r_y[0], r_hold[0], r_spin[0], -1e6

    # If depth == 1, return best root immediately!
    if max_d == 1:
        best_i = 0
        best_s = exp_score[0]
        for i in range(1, n_exp):
            if exp_score[i] > best_s:
                best_s = exp_score[i]
                best_i = i
        ri = exp_root[best_i]
        return r_piece[ri], r_rot[ri], r_x[ri], r_y[ri], r_hold[ri], r_spin[ri], best_s

    # --- PLY 2 .. max_d (Deduplicated Beam Search!) ---
    gamma_pow = 1.0
    for ply in range(2, max_d + 1):
        # Select top `beam_w` UNIQUE Zobrist states from exp[0..n_exp-1]
        order = np.argsort(-exp_score[:n_exp])
        n_beam = 0
        kept_hashes = np.zeros(beam_w, dtype=np.uint64)
        for oi in range(n_exp):
            idx = order[oi]
            h = exp_hash[idx]
            dup = False
            for kh in range(n_beam):
                if kept_hashes[kh] == h:
                    dup = True
                    break
            if dup:
                continue
            kept_hashes[n_beam] = h
            for ry in range(40):
                cur_rows[n_beam, ry] = exp_rows[idx, ry]
                cur_gb[n_beam, ry] = exp_gb[idx, ry]
            cur_held[n_beam] = exp_held[idx]
            cur_qidx[n_beam] = exp_qidx[idx]
            cur_b2b[n_beam] = exp_b2b[idx]
            cur_combo[n_beam] = exp_combo[idx]
            cur_inc[n_beam] = exp_inc[idx]
            cur_cumr[n_beam] = exp_cumr[idx]
            cur_root[n_beam] = exp_root[idx]
            n_beam += 1
            if n_beam >= beam_w:
                break

        if n_beam == 0:
            break

        gamma_pow *= step_gamma
        n_exp = 0
        for bi in range(n_beam):
            qi = cur_qidx[bi]
            if qi >= n_q:
                continue
            p_cur = next_q[qi]
            h_cur = cur_held[bi]
            b_rows = cur_rows[bi]
            b_gb = cur_gb[bi]
            b_b2b = cur_b2b[bi]
            b_cmb = cur_combo[bi]
            b_inc = cur_inc[bi]
            b_cumr = cur_cumr[bi]
            b_root = cur_root[bi]

            mh_b = 0
            for ry in range(39, -1, -1):
                if b_rows[ry] != 0:
                    mh_b = ry + 1
                    break

            for hu in range(2):
                if hu == 0:
                    p_play = p_cur
                    n_held = h_cur
                    n_qidx = qi + 1
                else:
                    if h_cur == p_cur:
                        continue
                    if h_cur == 7:
                        if qi + 1 >= n_q:
                            continue
                        p_play = next_q[qi + 1]
                        n_held = p_cur
                        n_qidx = qi + 2
                    else:
                        p_play = h_cur
                        n_held = p_cur
                        n_qidx = qi + 1

                cnt = _nb_gen_reachable_piece(
                    b_rows, p_play, False, out_rot, out_x, out_y, out_spin,
                    min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits,
                    kick_len, kick_x, kick_y, visited, rest_seen, q_x, q_y, q_rot, q_lrot, q_k4
                )
                has_t = (n_held == 2)
                if not has_t and n_qidx < n_q and next_q[n_qidx] == 2:
                    has_t = True
                if not has_t and n_qidx + 1 < n_q and next_q[n_qidx + 1] == 2:
                    has_t = True

                for i in range(cnt):
                    if n_exp >= cap_expand:
                        break
                    bval, sval, zh, atk, surge, nb2b, ncmb, lns, gbc, dead = _nb_apply_and_score(
                        b_rows, b_gb, tmp_rows, tmp_gb, p_play, out_rot[i], out_x[i], out_y[i], out_spin[i],
                        b_b2b, b_cmb, b_inc, mh_b, mult, has_t, weights,
                        min_x, min_y, rm_len, rm_dy, rm_bits, popcnt, z_row
                    )
                    if dead:
                        continue
                    new_cumr = b_cumr + gamma_pow * sval
                    tot_sc = new_cumr + gamma_pow * bval
                    for ry in range(40):
                        exp_rows[n_exp, ry] = tmp_rows[ry]
                        exp_gb[n_exp, ry] = tmp_gb[ry]
                    exp_held[n_exp] = n_held
                    exp_qidx[n_exp] = n_qidx
                    exp_b2b[n_exp] = nb2b
                    exp_combo[n_exp] = ncmb
                    ninc = b_inc - float(atk + surge)
                    exp_inc[n_exp] = ninc if ninc > 0.0 else 0.0
                    exp_cumr[n_exp] = new_cumr
                    exp_score[n_exp] = tot_sc
                    exp_root[n_exp] = b_root
                    b2b_k = nb2b if nb2b < 15 else 15
                    exp_hash[n_exp] = zh ^ z_held[n_held] ^ z_b2b[b2b_k]
                    n_exp += 1

        if n_exp == 0:
            # Fallback to best surviving beam state from previous ply
            ri = cur_root[0]
            return r_piece[ri], r_rot[ri], r_x[ri], r_y[ri], r_hold[ri], r_spin[ri], -1e5

    # Pick highest-scoring leaf across all expanded beam paths
    best_i = 0
    best_s = exp_score[0]
    for i in range(1, n_exp):
        if exp_score[i] > best_s:
            best_s = exp_score[i]
            best_i = i
    ri = exp_root[best_i]
    return r_piece[ri], r_rot[ri], r_x[ri], r_y[ri], r_hold[ri], r_spin[ri], best_s


# =============================================================================
# High-Level Python Wrapper Seamless With Tetrio1v1Env & FastBoard!
# =============================================================================
class NumbaAlienAgent:
    """ZZZTOJ-speed LLVM 5-6 Ply Beam Search Agent (Zero-Human-Data RL)."""

    def __init__(
        self,
        weights: np.ndarray,
        depth: int = 5,
        beam_w: int = 24,
        step_gamma: float = 0.92,
    ):
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.depth = int(depth)
        self.beam_w = int(beam_w)
        self.step_gamma = float(step_gamma)

    def select_move_raw(
        self,
        board: FastBoard,
        current: int,
        held: int,
        next_q: List[int],
        b2b: int,
        combo: int,
        inc: float,
        mult: float = 1.0,
        can_clutch: bool = False,
    ) -> Tuple[int, int, int, int, int, int, float]:
        rows_arr = np.asarray(board.rows, dtype=np.uint16)
        gb_arr = np.asarray(board.gb_cells, dtype=np.uint16)
        nq_arr = np.asarray(next_q[:6], dtype=np.int32)
        return nb_beam_search_best_move(
            rows_arr, gb_arr, int(current), int(held), nq_arr,
            int(b2b), int(combo), float(inc), float(mult), bool(can_clutch),
            self.weights, self.depth, self.beam_w, self.step_gamma,
            NB_MIN_X, NB_MAX_X, NB_MIN_Y, NB_MAX_Y, NB_SPAWN,
            NB_RM_LEN, NB_RM_DY, NB_RM_BITS, NB_KICK_LEN, NB_KICK_X, NB_KICK_Y,
            NB_POPCNT, NB_ZOBRIST_ROW, NB_ZOBRIST_HELD, NB_ZOBRIST_B2B,
        )

    def select_action_from_player(self, pstate, rules=SEASON2_LEAGUE_RULES) -> int:
        next_q = [int(p) for p in pstate.bag.peek_next(5)]
        bp, brot, bx, by, bhold, bspin, _ = self.select_move_raw(
            pstate.board, pstate.current, pstate.held, next_q,
            pstate.b2b, pstate.combo, float(pstate.pending_amount()),
            mult=float(rules.garbagemultiplier), can_clutch=bool(pstate.last_clear),
        )
        spin_str = "full" if bspin == 2 else ("mini" if bspin == 1 else None)
        # Match exact FastCandidate index in pstate.candidates
        cands = pstate.candidates
        for i, c in enumerate(cands):
            if (
                c.piece == bp
                and c.rot == brot
                and c.x == bx
                and c.y == by
                and bool(c.hold_used) == bool(bhold)
                and c.tspin_type == spin_str
            ):
                return i
        # Relaxed match (ignore O-piece symmetric rot or spin tie)
        for i, c in enumerate(cands):
            if c.piece == bp and c.x == bx and c.y == by and bool(c.hold_used) == bool(bhold):
                if c.piece == 1 or c.rot == brot:
                    return i
        return 0

    def save(self, path: Path, meta: Optional[dict] = None):
        import json
        payload = {
            "agent_type": "numba_alien_beam",
            "feature_names": FEATURE_NAMES_V2,
            "weights": self.weights.tolist(),
            "depth": self.depth,
            "beam_w": self.beam_w,
            "step_gamma": self.step_gamma,
            "meta": meta or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, depth: Optional[int] = None, beam_w: Optional[int] = None) -> "NumbaAlienAgent":
        import json
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            weights=np.asarray(d["weights"], dtype=np.float32),
            depth=int(depth if depth is not None else d.get("depth", 5)),
            beam_w=int(beam_w if beam_w is not None else d.get("beam_w", 24)),
            step_gamma=float(d.get("step_gamma", 0.92)),
        )


# =============================================================================
# Full Native LLVM Solo Attack Sprint + 1v1 Battle Simulator (12-Core prange!)
# =============================================================================
@nb.njit(nogil=True, cache=True)
def _nb_fill_bag(bag_buf, rng_state):
    """Exact TETR.IO Park-Miller 7-bag generator inside @njit (no Python calls!)."""
    # Fisher-Yates shuffle of [0..6]
    arr = np.arange(7, dtype=np.int32)
    s = rng_state
    for i in range(6, 0, -1):
        s = (s * np.int64(16807)) % np.int64(2147483647)
        j = int(s % (i + 1))
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp
    for i in range(7):
        bag_buf[i] = arr[i]
    return s


@nb.njit(nogil=True, cache=True)
def _nb_push_garbage(rows, gb, amt, hole_x):
    """Push `amt` garbage rows from bottom. Returns False on overflow."""
    for ry in range(40 - amt, 40):
        if rows[ry] != 0:
            return False
    for ry in range(39, amt - 1, -1):
        rows[ry] = rows[ry - amt]
        gb[ry] = gb[ry - amt]
    gmask = np.uint16(0x3FF ^ (1 << hole_x))
    for ry in range(amt):
        rows[ry] = gmask
        gb[ry] = gmask
    return True


@nb.njit(nogil=True, cache=True)
def _nb_play_solo_sprint(
    weights,
    seed,
    depth,
    beam_w,
    step_gamma,
    max_pieces,
    min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
):
    """Run 1 clean Season 2 Attack Efficiency Sprint (max_pieces) in pure LLVM.

    Returns (raw_app, max_b2b, tspin_pct, mini_pct, quad_pct, mean_holes, pieces).
    """
    rows = np.zeros(40, dtype=np.uint16)
    gb = np.zeros(40, dtype=np.uint16)
    n_stream = max_pieces + 28
    stream = np.zeros(n_stream, dtype=np.int32)
    bag_tmp = np.zeros(7, dtype=np.int32)
    rs = np.int64((seed * 1103515245 + 12345) & 0x7FFFFFFF)
    if rs <= 0:
        rs = np.int64(42)
    for b in range(n_stream // 7):
        rs = _nb_fill_bag(bag_tmp, rs)
        for k in range(7):
            stream[b * 7 + k] = bag_tmp[k]

    cur = stream[0]
    s_idx = 1
    held = 7
    b2b = 0
    combo = -1
    last_clear = False

    raw_atk_tot = 0
    max_b2b = 0
    tspins = 0
    minis = 0
    quads = 0
    clears_n = 0
    holes_sum = 0.0
    pieces = 0
    tmp_r = np.zeros(40, dtype=np.uint16)
    tmp_g = np.zeros(40, dtype=np.uint16)
    nq = np.zeros(5, dtype=np.int32)

    for step in range(max_pieces):
        for k in range(5):
            nq[k] = stream[s_idx + k]
        bp, brot, bx, by, bhold, bspin, _ = nb_beam_search_best_move(
            rows, gb, cur, held, nq, b2b, combo, 0.0, 1.0, last_clear,
            weights, depth, beam_w, step_gamma,
            min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
        )
        if bp < 0:
            break
        if bhold == 1:
            old = cur
            if held == 7:
                cur = stream[s_idx]
                s_idx += 1
            else:
                cur = held
            held = old
        _, _, _, atk, surge, nb2b, ncmb, lns, _, dead = _nb_apply_and_score(
            rows, gb, tmp_r, tmp_g, bp, brot, bx, by, bspin,
            b2b, combo, 0.0, 0, 1.0, False, weights,
            min_x, min_y, rm_len, rm_dy, rm_bits, popcnt, z_row,
        )
        if dead:
            break
        for ry in range(40):
            rows[ry] = tmp_r[ry]
            gb[ry] = tmp_g[ry]
        b2b = nb2b
        combo = ncmb
        last_clear = lns > 0
        raw_atk_tot += atk + surge
        if b2b > max_b2b:
            max_b2b = b2b
        if lns > 0:
            clears_n += 1
            if bspin == 2:
                tspins += 1
            elif bspin == 1:
                minis += 1
            elif lns >= 4:
                quads += 1
        # Quick hole count
        roof = np.uint16(0)
        h_now = 0
        for ry in range(23, -1, -1):
            rm = rows[ry]
            h_now += popcnt[roof & (~rm) & np.uint16(0x3FF)]
            roof |= rm
        holes_sum += h_now
        pieces += 1
        cur = stream[s_idx]
        s_idx += 1

    denom_p = pieces if pieces > 0 else 1
    denom_c = clears_n if clears_n > 0 else 1
    return (
        raw_atk_tot / float(denom_p),
        float(max_b2b),
        100.0 * tspins / float(denom_c),
        100.0 * minis / float(denom_c),
        100.0 * quads / float(denom_c),
        holes_sum / float(denom_p),
        float(pieces),
    )


@nb.njit(nogil=True, cache=True)
def _nb_play_1v1_match(
    w0,
    w1,
    seed,
    d0,
    bw0,
    d1,
    bw1,
    step_gamma,
    pps0,
    pps1,
    max_pieces,
    min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
):
    """Full native LLVM TETR.IO Season 2 1v1 Match (shared 7-Bag, garbage queue, combo blocking, surge, margin time!).

    Returns (win0, app0, vs0, max_b2b0, tspin_pct0, mini_pct0, quad_pct0, holes0, pieces0).
    """
    n_stream = max_pieces + 35
    stream = np.zeros(n_stream, dtype=np.int32)
    bag_tmp = np.zeros(7, dtype=np.int32)
    rs = np.int64((seed * 1103515245 + 12345) & 0x7FFFFFFF)
    if rs <= 0:
        rs = np.int64(42)
    for b in range(n_stream // 7):
        rs = _nb_fill_bag(bag_tmp, rs)
        for k in range(7):
            stream[b * 7 + k] = bag_tmp[k]

    # Per-player state arrays [2]
    rows = np.zeros((2, 40), dtype=np.uint16)
    gb = np.zeros((2, 40), dtype=np.uint16)
    cur = np.array([stream[0], stream[0]], dtype=np.int32)
    s_idx = np.array([1, 1], dtype=np.int32)
    held = np.array([7, 7], dtype=np.int32)
    b2b = np.array([0, 0], dtype=np.int32)
    combo = np.array([-1, -1], dtype=np.int32)
    last_clr = np.array([0, 0], dtype=np.int32)
    nxt_t = np.array([0.0, 0.001], dtype=np.float64)
    pps = np.array([pps0, pps1], dtype=np.float64)
    pcs = np.array([0, 0], dtype=np.int32)
    dead = np.array([0, 0], dtype=np.int32)

    # Garbage pending FIFO buffers [2, 64]
    pend_amt = np.zeros((2, 64), dtype=np.int32)
    pend_rf = np.zeros((2, 64), dtype=np.float64)
    pend_head = np.array([0, 0], dtype=np.int32)
    pend_tail = np.array([0, 0], dtype=np.int32)
    g_rng = np.array([rs ^ np.int64(0x5A5A5A), rs ^ np.int64(0xA5A5A5)], dtype=np.int64)
    g_col = np.array([int(g_rng[0] % 10), int(g_rng[1] % 10)], dtype=np.int32)

    # Telemetry for player 0
    raw_atk0 = 0
    gb_clr0 = 0
    max_b2b0 = 0
    tsp0 = 0
    mini0 = 0
    quad0 = 0
    clrs0 = 0
    holes_sum0 = 0.0

    tmp_r = np.zeros(40, dtype=np.uint16)
    tmp_g = np.zeros(40, dtype=np.uint16)
    nq = np.zeros(5, dtype=np.int32)

    while dead[0] == 0 and dead[1] == 0 and pcs[0] < max_pieces and pcs[1] < max_pieces:
        p = 0 if nxt_t[0] <= nxt_t[1] else 1
        o = 1 - p
        t_sec = nxt_t[p]
        cur_f = t_sec * 60.0
        mult = 1.0 + (t_sec - 60.0) * 0.02 if t_sec > 60.0 else 1.0

        # Pending incoming amount for p
        inc_p = 0
        for qi in range(pend_head[p], pend_tail[p]):
            inc_p += pend_amt[p, qi & 63]

        si = s_idx[p]
        for k in range(5):
            nq[k] = stream[si + k]

        if p == 0:
            bp, brot, bx, by, bhold, bspin, _ = nb_beam_search_best_move(
                rows[0], gb[0], cur[0], held[0], nq, b2b[0], combo[0], float(inc_p), mult, last_clr[0] == 1,
                w0, d0, bw0, step_gamma,
                min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
            )
        else:
            bp, brot, bx, by, bhold, bspin, _ = nb_beam_search_best_move(
                rows[1], gb[1], cur[1], held[1], nq, b2b[1], combo[1], float(inc_p), mult, last_clr[1] == 1,
                w1, d1, bw1, step_gamma,
                min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
            )

        if bp < 0:
            dead[p] = 1
            break

        if bhold == 1:
            old = cur[p]
            if held[p] == 7:
                cur[p] = stream[s_idx[p]]
                s_idx[p] += 1
            else:
                cur[p] = held[p]
            held[p] = old

        _, _, _, atk, surge, nb2b, ncmb, lns, gbc, lock_dead = _nb_apply_and_score(
            rows[p], gb[p], tmp_r, tmp_g, bp, brot, bx, by, bspin,
            b2b[p], combo[p], float(inc_p), 0, mult, False, w0 if p == 0 else w1,
            min_x, min_y, rm_len, rm_dy, rm_bits, popcnt, z_row,
        )
        for ry in range(40):
            rows[p, ry] = tmp_r[ry]
            gb[p, ry] = tmp_g[ry]
        b2b[p] = nb2b
        combo[p] = ncmb
        last_clr[p] = 1 if lns > 0 else 0
        pcs[p] += 1

        total_out = atk + surge
        if p == 0:
            raw_atk0 += total_out
            gb_clr0 += gbc
            if nb2b > max_b2b0:
                max_b2b0 = nb2b
            if lns > 0:
                clrs0 += 1
                if bspin == 2:
                    tsp0 += 1
                elif bspin == 1:
                    mini0 += 1
                elif lns >= 4:
                    quad0 += 1
            roof = np.uint16(0)
            hn = 0
            for ry in range(23, -1, -1):
                rm = rows[0, ry]
                hn += popcnt[roof & (~rm) & np.uint16(0x3FF)]
                roof |= rm
            holes_sum0 += hn

        # Cancel pending garbage then send remainder to opponent o
        rem_atk = total_out
        while rem_atk > 0 and pend_head[p] < pend_tail[p]:
            slot = pend_head[p] & 63
            take = rem_atk if rem_atk < pend_amt[p, slot] else pend_amt[p, slot]
            rem_atk -= take
            pend_amt[p, slot] -= take
            if pend_amt[p, slot] <= 0:
                pend_head[p] += 1
                g_rng[p] = (g_rng[p] * np.int64(16807)) % np.int64(2147483647)
                g_col[p] = int(g_rng[p] % 10)
        if rem_atk > 0 and (pend_tail[o] - pend_head[o]) < 60:
            slot = pend_tail[o] & 63
            pend_amt[o, slot] = rem_atk
            pend_rf[o, slot] = cur_f + 25.0  # garbagespeed(20) + garbageare(5)
            pend_tail[o] += 1

        # Combo blocking: if no clear & no attack, tank ready garbage up to cap=8
        if lns == 0 and total_out == 0:
            tanked = 0
            while tanked < 8 and pend_head[p] < pend_tail[p]:
                slot = pend_head[p] & 63
                if pend_rf[p, slot] > cur_f + 1e-6:
                    break
                take = 8 - tanked
                if pend_amt[p, slot] < take:
                    take = pend_amt[p, slot]
                if not _nb_push_garbage(rows[p], gb[p], take, g_col[p]):
                    dead[p] = 1
                    break
                tanked += take
                pend_amt[p, slot] -= take
                if pend_amt[p, slot] <= 0:
                    pend_head[p] += 1
                    g_rng[p] = (g_rng[p] * np.int64(16807)) % np.int64(2147483647)
                    g_col[p] = int(g_rng[p] % 10)

        if lock_dead:
            dead[p] = 1
            break

        cur[p] = stream[s_idx[p]]
        s_idx[p] += 1
        nxt_t[p] += 1.0 / pps[p]

    if dead[0] == 1 and dead[1] == 0:
        win0 = 0.0
    elif dead[1] == 1 and dead[0] == 0:
        win0 = 1.0
    else:
        win0 = 0.5

    dur_s = nxt_t[0] if nxt_t[0] > nxt_t[1] else nxt_t[1]
    if dur_s < 0.05:
        dur_s = 0.05
    dp0 = pcs[0] if pcs[0] > 0 else 1
    dc0 = clrs0 if clrs0 > 0 else 1
    app0 = raw_atk0 / float(dp0)
    vs0 = (raw_atk0 + gb_clr0) / dur_s * 100.0
    return (
        win0,
        app0,
        vs0,
        float(max_b2b0),
        100.0 * tsp0 / float(dc0),
        100.0 * mini0 / float(dc0),
        100.0 * quad0 / float(dc0),
        holes_sum0 / float(dp0),
        float(pcs[0]),
    )


@nb.njit(parallel=True, nogil=True, cache=True)
def nb_eval_population_parallel(
    pop_w,
    champ_w,
    match_seeds,
    solo_seeds,
    depth,
    beam_w,
    champ_depth,
    champ_bw,
    step_gamma,
    min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
):
    """Evaluate entire CEM/CMA-ES population across all 12 CPU cores with ZERO GIL!

    Returns array [P, 10]: (fitness, wr_1v1, app_1v1, app_solo, vs_1v1, max_b2b, tsp_pct, mini_pct, quad_pct, holes).
    """
    n_pop = pop_w.shape[0]
    n_m = len(match_seeds)
    n_s = len(solo_seeds)
    n_c = champ_w.shape[0]
    out = np.zeros((n_pop, 10), dtype=np.float64)

    for i in nb.prange(n_pop):
        wi = pop_w[i]
        wr_s = 0.0
        app1_s = 0.0
        vs1_s = 0.0
        b2b_s = 0.0
        tsp_s = 0.0
        mini_s = 0.0
        quad_s = 0.0
        hol_s = 0.0

        for m in range(n_m):
            cw = champ_w[m % n_c]
            opp_pps = 3.5 + 0.15 * (m % 3)  # 3.50, 3.65, 3.80 PPS
            w0, a0, v0, b0, t0, mn0, q0, h0, _ = _nb_play_1v1_match(
                wi, cw, match_seeds[m], depth, beam_w, champ_depth, champ_bw,
                step_gamma, 3.5, opp_pps, 160,
                min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
            )
            wr_s += w0
            app1_s += a0
            vs1_s += v0
            b2b_s += b0
            tsp_s += t0
            mini_s += mn0
            quad_s += q0
            hol_s += h0

        app_solo_s = 0.0
        for s in range(n_s):
            sa, sb, st, smn, sq, sh, _ = _nb_play_solo_sprint(
                wi, solo_seeds[s], depth, beam_w, step_gamma, 110,
                min_x, max_x, min_y, max_y, spawn_tbl, rm_len, rm_dy, rm_bits, kick_len, kick_x, kick_y, popcnt, z_row, z_held, z_b2b,
            )
            app_solo_s += sa
            b2b_s += sb
            tsp_s += st
            mini_s += smn
            quad_s += sq
            hol_s += sh

        wr_1v1 = wr_s / float(n_m) if n_m > 0 else 0.0
        app_1v1 = app1_s / float(n_m) if n_m > 0 else 0.0
        vs_1v1 = vs1_s / float(n_m) if n_m > 0 else 0.0
        app_solo = app_solo_s / float(n_s) if n_s > 0 else 0.0
        denom_tot = float(n_m + n_s) if (n_m + n_s) > 0 else 1.0
        mb2b = b2b_s / denom_tot
        mtsp = tsp_s / denom_tot
        mmini = mini_s / denom_tot
        mquad = quad_s / denom_tot
        mhol = hol_s / denom_tot

        # Pure Season 2 Monster Fitness: Win Rate + Heavy 1v1 APP + Solo Attack Factory APP + VS!
        fit = 45.0 * wr_1v1 + 75.0 * app_1v1 + 55.0 * app_solo + 0.12 * vs_1v1
        out[i, 0] = fit
        out[i, 1] = wr_1v1
        out[i, 2] = app_1v1
        out[i, 3] = app_solo
        out[i, 4] = vs_1v1
        out[i, 5] = mb2b
        out[i, 6] = mtsp
        out[i, 7] = mmini
        out[i, 8] = mquad
        out[i, 9] = mhol
    return out
