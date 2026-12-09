"""Zero-Copy Python `ctypes` wrapper for native Rust Level-2 Season 2 Engine (`tetrio_rust_engine.dll`).

100% drop-in compatible with `NumbaAlienAgent`, `Tetrio1v1Env`, `FastBoard`, and `web_server.py`.
"""
import ctypes
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from rl_algo.numba_search import FEATURE_NAMES_V2, N_FEATURES_V2
from rl_env.fast_board import SEASON2_LEAGUE_RULES, FastBoard

_ROOT = Path(__file__).resolve().parent.parent
_LIB_NAMES = ("tetrio_rust_engine.dll", "libtetrio_rust_engine.so", "libtetrio_rust_engine.dylib")
_DLL_SEARCH_DIRS = (
    _ROOT / "rust_engine" / "target" / "release",
    _ROOT / "release_models",
)
_LIB_CACHE = None


def _resolve_default_lib() -> Path:
    for d in _DLL_SEARCH_DIRS:
        for name in _LIB_NAMES:
            cand = d / name
            if cand.exists():
                return cand
    return _DLL_SEARCH_DIRS[0] / _LIB_NAMES[0]


def load_rust_lib(dll_path: Optional[Path] = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and dll_path is None:
        return _LIB_CACHE
    path = Path(dll_path) if dll_path is not None else _resolve_default_lib()
    if not path.exists():
        raise FileNotFoundError(
            f"Rust cdylib not found in {[str(d) for d in _DLL_SEARCH_DIRS]}; "
            "place prebuilt `tetrio_rust_engine.dll` in `release_models/` or build with `cargo build --release` in `rust_engine/`."
        )
    lib = ctypes.CDLL(str(path))

    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.rust_calc_combat.argtypes = [
        ctypes.c_int32, ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint8, ctypes.c_int32, ctypes.c_double, c_i32_p,
    ]
    lib.rust_calc_combat.restype = None

    lib.rust_gen_reachable.argtypes = [
        c_u16_p, c_u16_p, ctypes.c_int32, ctypes.c_uint8,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.rust_gen_reachable.restype = ctypes.c_int32

    lib.rust_eval_afterstate.argtypes = [
        c_u16_p, c_u16_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
        ctypes.c_double, ctypes.c_uint8, c_f32_p, c_f32_p, c_f32_p, c_u64_p,
    ]
    lib.rust_eval_afterstate.restype = ctypes.c_int32

    lib.rust_beam_search_best_move.argtypes = [
        c_u16_p, c_u16_p, ctypes.c_int32, ctypes.c_int32, c_i32_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_double, ctypes.c_uint8,
        c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, c_i32_p, c_f32_p,
    ]
    lib.rust_beam_search_best_move.restype = None

    lib.rust_play_solo_sprint.argtypes = [
        c_f32_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, c_f64_p,
    ]
    lib.rust_play_solo_sprint.restype = None

    lib.rust_eval_population_parallel.argtypes = [
        c_f32_p, ctypes.c_int32, c_f32_p, ctypes.c_int32,
        c_i64_p, ctypes.c_int32, c_i64_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32, ctypes.c_int32, c_f64_p,
    ]
    lib.rust_eval_population_parallel.restype = None

    if dll_path is None:
        _LIB_CACHE = lib
    return lib


def rust_eval_population(
    pop_w: np.ndarray,
    champ_w: np.ndarray,
    match_seeds: np.ndarray,
    solo_seeds: np.ndarray,
    depth: int,
    beam_w: int,
    champ_depth: int,
    champ_bw: int,
    step_gamma: float = 0.92,
    max_pieces_1v1: int = 160,
    max_pieces_solo: int = 110,
) -> np.ndarray:
    """Zero-copy 12-thread Rayon parallel CEM generation evaluation -> [P, 10] float64."""
    lib = load_rust_lib()
    pw = np.ascontiguousarray(pop_w, dtype=np.float32)
    cw = np.ascontiguousarray(champ_w, dtype=np.float32)
    ms = np.ascontiguousarray(match_seeds, dtype=np.int64)
    ss = np.ascontiguousarray(solo_seeds, dtype=np.int64)
    out = np.empty((pw.shape[0], 10), dtype=np.float64)
    lib.rust_eval_population_parallel(
        pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(pw.shape[0]),
        cw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(cw.shape[0]),
        ms.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), int(len(ms)),
        ss.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), int(len(ss)),
        int(depth), int(beam_w), int(champ_depth), int(champ_bw),
        ctypes.c_float(step_gamma), int(max_pieces_1v1), int(max_pieces_solo),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def rust_play_solo(
    weights: np.ndarray,
    seed: int,
    depth: int = 5,
    beam_w: int = 24,
    step_gamma: float = 0.92,
    max_pieces: int = 120,
) -> np.ndarray:
    lib = load_rust_lib()
    w = np.ascontiguousarray(weights, dtype=np.float32)
    out = np.empty(7, dtype=np.float64)
    lib.rust_play_solo_sprint(
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(seed), int(depth), int(beam_w), ctypes.c_float(step_gamma), int(max_pieces),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


class RustAlienAgent:
    """Native Rust Level-2 5-6 Ply Beam Search Agent (Zero-Copy ctypes, drop-in compatible with NumbaAlienAgent)."""

    def __init__(
        self,
        weights: np.ndarray,
        depth: int = 6,
        beam_w: int = 24,
        step_gamma: float = 0.92,
    ):
        self.lib = load_rust_lib()
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.depth = int(depth)
        self.beam_w = int(beam_w)
        self.step_gamma = float(step_gamma)
        self._out_mv = np.zeros(6, dtype=np.int32)
        self._out_sc = ctypes.c_float(0.0)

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
        rows_arr = np.ascontiguousarray(board.rows, dtype=np.uint16)
        gb_arr = np.ascontiguousarray(board.gb_cells, dtype=np.uint16)
        nq_arr = np.ascontiguousarray(next_q[:6], dtype=np.int32)
        self.lib.rust_beam_search_best_move(
            rows_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            gb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(current), int(held),
            nq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(len(nq_arr)),
            int(b2b), int(combo), ctypes.c_float(inc), ctypes.c_double(mult),
            ctypes.c_uint8(1 if can_clutch else 0),
            self.weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(self.depth), int(self.beam_w), ctypes.c_float(self.step_gamma),
            self._out_mv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(self._out_sc),
        )
        m = self._out_mv
        return int(m[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), float(self._out_sc.value)

    def select_action_from_player(self, pstate, rules=SEASON2_LEAGUE_RULES) -> int:
        next_q = [int(p) for p in pstate.bag.peek_next(5)]
        bp, brot, bx, by, bhold, bspin, _ = self.select_move_raw(
            pstate.board, pstate.current, pstate.held, next_q,
            pstate.b2b, pstate.combo, float(pstate.pending_amount()),
            mult=float(rules.garbagemultiplier), can_clutch=bool(pstate.last_clear),
        )
        spin_str = "full" if bspin == 2 else ("mini" if bspin == 1 else None)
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
        for i, c in enumerate(cands):
            if c.piece == bp and c.x == bx and c.y == by and bool(c.hold_used) == bool(bhold):
                if c.piece == 1 or c.rot == brot:
                    return i
        return 0

    def save(self, path: Path, meta: Optional[dict] = None):
        payload = {
            "agent_type": "rust_alien_beam",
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
    def load(cls, path: Path, depth: Optional[int] = None, beam_w: Optional[int] = None) -> "RustAlienAgent":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            weights=np.asarray(d["weights"], dtype=np.float32),
            depth=int(depth if depth is not None else d.get("depth", 6)),
            beam_w=int(beam_w if beam_w is not None else d.get("beam_w", 24)),
            step_gamma=float(d.get("step_gamma", 0.92)),
        )
