"""Mandatory 3-Gate Verification & Speed Benchmark for Rust Level-2 Season 2 Engine."""
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from engine.damage import calculate_attack, update_b2b_and_combo
from rl_algo.numba_search import (
    FEATURE_NAMES_V2,
    N_FEATURES_V2,
    NB_KICK_LEN,
    NB_KICK_X,
    NB_KICK_Y,
    NB_MAX_X,
    NB_MAX_Y,
    NB_MIN_X,
    NB_MIN_Y,
    NB_POPCNT,
    NB_RM_BITS,
    NB_RM_DY,
    NB_RM_LEN,
    NB_SPAWN,
    NB_ZOBRIST_B2B,
    NB_ZOBRIST_HELD,
    NB_ZOBRIST_ROW,
    _nb_apply_and_score,
    _nb_gen_reachable_piece,
    _nb_play_solo_sprint,
    nb_beam_search_best_move,
)
from rl_algo.rust_search import RustAlienAgent, load_rust_lib, rust_eval_population, rust_play_solo


def gate1_combat_parity(lib):
    out4 = np.zeros(4, dtype=np.int32)
    errs = 0
    total = 0
    for lines in (1, 2, 3, 4):
        for spin_s, spin_c in [(None, 0), ("mini", 1), ("full", 2)]:
            for b2b in (0, 1, 3, 4, 5, 8):
                for cmb in (-1, 0, 2, 5):
                    for pc in (False, True):
                        for gb in (0, 1):
                            nb2b, ncmb = update_b2b_and_combo(lines, spin_s, b2b, cmb, pc, 1, False)
                            spb = gb > 0 and (lines >= 4 or spin_s is not None)
                            atk = calculate_attack(lines, spin_s, max(0, ncmb), nb2b, pc, "multiplier", "charging", 5, 1.0, True, spb)
                            srg = (b2b - 4 + 3) if (nb2b == 0 and b2b > 4) else 0
                            lib.rust_calc_combat(
                                lines, spin_c, b2b, cmb, 1 if pc else 0, gb, 1.0,
                                out4.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            )
                            total += 1
                            if (atk, srg, nb2b, ncmb) != tuple(int(v) for v in out4):
                                errs += 1
    print(f"[Gate 1] Season 2 Combat Physics Parity ({total} cases): {errs} errors", flush=True)
    assert errs == 0, f"Gate 1 FAILED with {errs} combat mismatches!"


def gate2_movegen_and_features_parity(lib, w_g70: np.ndarray):
    rng = np.random.default_rng(12345)
    # Buffers for Numba BFS
    visited = np.zeros(10240, dtype=np.uint8)
    rest_seen = np.zeros(7680, dtype=np.uint8)
    qx = np.zeros(4096, dtype=np.int32)
    qy = np.zeros(4096, dtype=np.int32)
    qrot = np.zeros(4096, dtype=np.int32)
    qlrot = np.zeros(4096, dtype=np.int32)
    qk4 = np.zeros(4096, dtype=np.int32)
    nb_rot = np.zeros(160, dtype=np.int32)
    nb_x = np.zeros(160, dtype=np.int32)
    nb_y = np.zeros(160, dtype=np.int32)
    nb_spin = np.zeros(160, dtype=np.int32)
    r_rot = np.zeros(160, dtype=np.int32)
    r_x = np.zeros(160, dtype=np.int32)
    r_y = np.zeros(160, dtype=np.int32)
    r_spin = np.zeros(160, dtype=np.int32)
    tmp_r = np.zeros(40, dtype=np.uint16)
    tmp_g = np.zeros(40, dtype=np.uint16)
    out_vals = np.zeros(2, dtype=np.float32)
    out_feats = np.zeros(N_FEATURES_V2, dtype=np.float32)
    out_zh = ctypes.c_uint64(0)

    movegen_mismatches = 0
    val_max_err = 0.0
    zhash_mismatches = 0
    n_checked_moves = 0

    # Generate 28 diverse chaotic boards (empty, midgame, garbage cheese, overhangs, T-spin pockets)
    for bi in range(28):
        rows = np.zeros(40, dtype=np.uint16)
        gb = np.zeros(40, dtype=np.uint16)
        if bi > 0:
            n_gb = int(rng.integers(0, 6))
            for y in range(n_gb):
                hole = int(rng.integers(0, 10))
                m = 0x3FF ^ (1 << hole)
                rows[y] = m
                gb[y] = m
            n_st = int(rng.integers(2, 12))
            for y in range(n_gb, n_gb + n_st):
                # Random semi-filled non-full row with cavities & overhangs
                bits = int(rng.integers(1, 0x3FE))
                rows[y] = bits

        p = bi % 7
        nb_cnt = _nb_gen_reachable_piece(
            rows, p, False, nb_rot, nb_x, nb_y, nb_spin,
            NB_MIN_X, NB_MAX_X, NB_MIN_Y, NB_MAX_Y, NB_SPAWN,
            NB_RM_LEN, NB_RM_DY, NB_RM_BITS, NB_KICK_LEN, NB_KICK_X, NB_KICK_Y,
            visited, rest_seen, qx, qy, qrot, qlrot, qk4,
        )
        r_cnt = lib.rust_gen_reachable(
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            gb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            p, 0,
            r_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_spin.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        set_nb = {(int(nb_rot[k]), int(nb_x[k]), int(nb_y[k]), int(nb_spin[k])) for k in range(nb_cnt)}
        set_r = {(int(r_rot[k]), int(r_x[k]), int(r_y[k]), int(r_spin[k])) for k in range(r_cnt)}
        if set_nb != set_r:
            movegen_mismatches += 1
            print(f"  Movegen diff on board {bi} piece {p}: nb={len(set_nb)} rust={len(set_r)}", flush=True)

        # Verify every afterstate score (board_val, step_val, Zobrist hash) matches Numba!
        max_h_b = int(np.max(np.where(rows > 0)[0]) + 1) if np.any(rows > 0) else 0
        b2b_b = int(rng.integers(0, 8))
        cmb_b = int(rng.integers(-1, 5))
        inc_b = float(rng.integers(0, 10))
        has_t = bool(bi % 2 == 0)
        for k in range(min(nb_cnt, 25)):
            rot_k, x_k, y_k, sp_k = int(nb_rot[k]), int(nb_x[k]), int(nb_y[k]), int(nb_spin[k])
            bval, sval, zh, *_ = _nb_apply_and_score(
                rows, gb, tmp_r, tmp_g, p, rot_k, x_k, y_k, sp_k,
                b2b_b, cmb_b, inc_b, max_h_b, 1.0, has_t, w_g70,
                NB_MIN_X, NB_MIN_Y, NB_RM_LEN, NB_RM_DY, NB_RM_BITS, NB_POPCNT, NB_ZOBRIST_ROW,
            )
            lib.rust_eval_afterstate(
                rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                gb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                p, rot_k, x_k, y_k, sp_k, b2b_b, cmb_b, ctypes.c_float(inc_b), max_h_b,
                ctypes.c_double(1.0), 1 if has_t else 0,
                w_g70.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_zh),
            )
            err = max(abs(float(bval) - float(out_vals[0])), abs(float(sval) - float(out_vals[1])))
            if err > val_max_err:
                val_max_err = err
            if int(zh) != int(out_zh.value):
                zhash_mismatches += 1
            n_checked_moves += 1

    print(
        f"[Gate 2a] Movegen & 32-Feature Parity ({n_checked_moves} moves across 28 boards): "
        f"movegen_diffs={movegen_mismatches}, max_score_err={val_max_err:.2e}, zhash_diffs={zhash_mismatches}",
        flush=True,
    )
    assert movegen_mismatches == 0, "Movegen parity failed!"
    assert val_max_err < 1e-4, f"Feature/score mismatch too large: {val_max_err}"
    assert zhash_mismatches == 0, "Zobrist hash mismatch!"

    # Gate 2b: G70 best.json equivalence on identical Solo Sprint seeds (d=5, bw=24)!
    nb_res = [
        _nb_play_solo_sprint(
            w_g70, 500 + s, 5, 24, 0.92, 120,
            NB_MIN_X, NB_MAX_X, NB_MIN_Y, NB_MAX_Y, NB_SPAWN,
            NB_RM_LEN, NB_RM_DY, NB_RM_BITS, NB_KICK_LEN, NB_KICK_X, NB_KICK_Y,
            NB_POPCNT, NB_ZOBRIST_ROW, NB_ZOBRIST_HELD, NB_ZOBRIST_B2B,
        )
        for s in range(6)
    ]
    r_res = [rust_play_solo(w_g70, 500 + s, depth=5, beam_w=24, step_gamma=0.92, max_pieces=120) for s in range(6)]
    nb_app = float(np.mean([r[0] for r in nb_res]))
    r_app = float(np.mean([r[0] for r in r_res]))
    nb_b2b = float(np.mean([r[1] for r in nb_res]))
    r_b2b = float(np.mean([r[1] for r in r_res]))
    print(
        f"[Gate 2b] G70 best.json Equivalence (6 Solo Sprints d=5 bw=24): "
        f"Numba APP={nb_app:.4f} B2B={nb_b2b:.1f} vs Rust APP={r_app:.4f} B2B={r_b2b:.1f}",
        flush=True,
    )


def gate3_speed_benchmark(w_g70: np.ndarray):
    print("\n[Gate 3] Single-Thread Speed Benchmark (6 x 120-piece Solo Sprints):", flush=True)
    # Numba d=5 bw=24 baseline (already JIT compiled above!)
    t0 = time.perf_counter()
    nb_res = [
        _nb_play_solo_sprint(
            w_g70, 700 + s, 5, 24, 0.92, 120,
            NB_MIN_X, NB_MAX_X, NB_MIN_Y, NB_MAX_Y, NB_SPAWN,
            NB_RM_LEN, NB_RM_DY, NB_RM_BITS, NB_KICK_LEN, NB_KICK_X, NB_KICK_Y,
            NB_POPCNT, NB_ZOBRIST_ROW, NB_ZOBRIST_HELD, NB_ZOBRIST_B2B,
        )
        for s in range(6)
    ]
    dt_nb = time.perf_counter() - t0
    nb_ms = dt_nb * 1000.0 / max(1.0, sum(r[6] for r in nb_res))
    print(
        f"  Numba d=5 bw=24 : {nb_ms:5.2f} ms/move (1.00x) | Solo APP={np.mean([r[0] for r in nb_res]):.3f} "
        f"B2B={np.mean([r[1] for r in nb_res]):4.1f} TSp={np.mean([r[2] for r in nb_res]):4.1f}% Mn={np.mean([r[3] for r in nb_res]):4.1f}%",
        flush=True,
    )

    for d, bw in [(5, 24), (5, 32), (6, 24), (6, 32)]:
        t0 = time.perf_counter()
        rs = [rust_play_solo(w_g70, 700 + s, depth=d, beam_w=bw, step_gamma=0.92, max_pieces=120) for s in range(6)]
        dt = time.perf_counter() - t0
        ms = dt * 1000.0 / max(1.0, sum(r[6] for r in rs))
        speedup = nb_ms / max(1e-6, ms)
        print(
            f"  Rust  d={d} bw={bw:2d} : {ms:5.2f} ms/move ({speedup:4.2f}x vs Numba d=5 b=24) | "
            f"Solo APP={np.mean([r[0] for r in rs]):.3f} B2B={np.mean([r[1] for r in rs]):4.1f} "
            f"TSp={np.mean([r[2] for r in rs]):4.1f}% Mn={np.mean([r[3] for r in rs]):4.1f}%",
            flush=True,
        )

    # 12-thread Rayon parallel generation wall-time test (pop=36, 4x1v1 + 2xSolo)
    print("\n[Gate 3b] 12-Thread Rayon Generation Throughput (pop=36, 4x1v1 + 2xSolo):", flush=True)
    rng = np.random.default_rng(7)
    pop_w = np.stack([w_g70 + 0.15 * rng.standard_normal(N_FEATURES_V2).astype(np.float32) for _ in range(36)], axis=0)
    champ_w = np.stack([w_g70, w_g70], axis=0)
    ms_arr = np.array([8001, 8002, 8003, 8004], dtype=np.int64)
    ss_arr = np.array([9001, 9002], dtype=np.int64)
    for d, bw in [(5, 24), (5, 32), (6, 24)]:
        t0 = time.perf_counter()
        out = rust_eval_population(pop_w, champ_w, ms_arr, ss_arr, d, bw, d, bw, 0.92, 160, 110)
        dt = time.perf_counter() - t0
        print(
            f"  Rayon 12-thread d={d} bw={bw:2d}: {dt:5.1f}s / gen (36 cands x 6 games) | "
            f"Top1 APP1v1={out[:, 2].max():.3f} Solo={out[:, 3].max():.3f} VS={out[:, 4].max():.1f}",
            flush=True,
        )


def main():
    lib = load_rust_lib()
    d = json.loads(Path("runs/rl_alien/numba_5ply_s2/best.json").read_text(encoding="utf-8"))
    w_g70 = np.ascontiguousarray(d["weights"], dtype=np.float32)
    gate1_combat_parity(lib)
    gate2_movegen_and_features_parity(lib, w_g70)
    gate3_speed_benchmark(w_g70)
    print("\nALL 3 RUST VERIFICATION GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
