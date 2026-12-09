"""Generate exact compile-time Rust lookup tables (`rust_engine/src/tables.rs`) matching fast_board.py."""
from pathlib import Path
from rl_algo.numba_search import (
    NB_KICK_LEN,
    NB_KICK_X,
    NB_KICK_Y,
    NB_MAX_X,
    NB_MAX_Y,
    NB_MIN_X,
    NB_MIN_Y,
    NB_RM_BITS,
    NB_RM_DY,
    NB_RM_LEN,
    NB_SPAWN,
    NB_ZOBRIST_B2B,
    NB_ZOBRIST_HELD,
    NB_ZOBRIST_ROW,
)


def fmt_arr(a, ty=""):
    if a.ndim == 1:
        return "[" + ", ".join(f"{int(x)}{ty}" for x in a) + "]"
    return "[" + ", ".join(fmt_arr(sub, ty) for sub in a) + "]"


def main():
    lines = [
        "//! Auto-generated bit-for-bit lookup tables from rl_algo/numba_search.py & rl_env/fast_board.py.",
        "#![allow(dead_code)]",
        f"pub const MIN_X: [[i32; 4]; 7] = {fmt_arr(NB_MIN_X)};",
        f"pub const MAX_X: [[i32; 4]; 7] = {fmt_arr(NB_MAX_X)};",
        f"pub const MIN_Y: [[i32; 4]; 7] = {fmt_arr(NB_MIN_Y)};",
        f"pub const MAX_Y: [[i32; 4]; 7] = {fmt_arr(NB_MAX_Y)};",
        f"pub const SPAWN: [[i32; 2]; 7] = {fmt_arr(NB_SPAWN)};",
        f"pub const RM_LEN: [[[usize; 10]; 4]; 7] = {fmt_arr(NB_RM_LEN)};",
        f"pub const RM_DY: [[[[i32; 4]; 10]; 4]; 7] = {fmt_arr(NB_RM_DY)};",
        f"pub const RM_BITS: [[[[u16; 4]; 10]; 4]; 7] = {fmt_arr(NB_RM_BITS)};",
        f"pub const KICK_LEN: [[[usize; 4]; 4]; 7] = {fmt_arr(NB_KICK_LEN)};",
        f"pub const KICK_X: [[[[i32; 6]; 4]; 4]; 7] = {fmt_arr(NB_KICK_X)};",
        f"pub const KICK_Y: [[[[i32; 6]; 4]; 4]; 7] = {fmt_arr(NB_KICK_Y)};",
        f"pub const ZOBRIST_HELD: [u64; 8] = {fmt_arr(NB_ZOBRIST_HELD, 'u64')};",
        f"pub const ZOBRIST_B2B: [u64; 16] = {fmt_arr(NB_ZOBRIST_B2B, 'u64')};",
        "pub const ZOBRIST_ROW: [[u64; 1024]; 24] = [",
    ]
    for ry in range(24):
        lines.append("    [" + ", ".join(f"{int(x)}u64" for x in NB_ZOBRIST_ROW[ry]) + "],")
    lines.append("];")
    out = Path("rust_engine/src/tables.rs")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
