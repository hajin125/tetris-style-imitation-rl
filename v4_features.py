"""Schema-v4 feature engineering, parallel .ttrm caching, and batch collation.

Fixes schema-v3 garbage color-blindness and adds Season 2 X+ tactical features while
preserving 100% of schema-v3 keys for exact v29 weight initialization & opponent compatibility:
  - board_garbage, opp_board_garbage: [1, 40, 10] uint8 masks of garbage cells (cell == 8)
  - v4_context [23]:
      piece_count/100 (1), bag_phase one-hot (7), remaining_bag_7bit (7),
      b2b_surge_ready (1), b2b_surge_val (1), incoming_log1p (1), incoming_urgent (1),
      opp_max_h (1), opp_garbage_h (1), opp_b2b (1), opp_pending (1)
  - cand_v4_features [K, 10]:
      garbage_cleared/4, is_special_bonus, surge_attack/20, b2b_will_break,
      cancel_amount/20, post_cancel_pending/40, will_tank_amount/8,
      combo_blocking_saved/8, height_delta/10, holes_delta/10
  - Plus per-decision round metadata for Step 2 weighting, Step 3 X+ style analysis,
    Step 4 Offline Critic Pretraining (round_win, round_steps_left), and Step 5 GAIL.
"""
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset import ENCODED_KEYS, encode_sample
from engine.pieces import PieceType
from engine.rng import BagGenerator
from engine.rules import GameRules
from parser.tetrio_replay import KNOWN_PLAYER_UIDS, _simulate

# Mirror Season 2 League default rules cleanly without importing rl_env at top level
_DEFAULT_S2_RULES = GameRules(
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

FEATURE_SCHEMA_V4 = 4
V4_CONTEXT_DIM = 23
V4_CAND_DIM = 10

V4_EXTRA_KEYS = (
    "board_garbage",
    "opp_board_garbage",
    "v4_context",
    "cand_v4_features",
)
V4_META_KEYS = (
    "piece_idx",
    "has_board_garbage",
    "round_win",
    "round_steps_left",
    "round_ids",
    "frames",
    "ready_incoming",
    "opp_max_h_raw",
    "opp_b2b_raw",
    "opp_pending_raw",
    "target_garbage_cleared",
    "target_surge_attack",
    "target_cancel_amount",
    "target_will_tank",
    "target_combo_blocked",
)


def compute_remaining_bag_mask(rem_pieces: List[int]) -> np.ndarray:
    """Return 7-bit float32 indicator of pieces remaining in the current 7-bag."""
    mask = np.zeros(7, dtype=np.float32)
    if not rem_pieces:
        mask[:] = 1.0
        return mask
    for p in rem_pieces:
        pi = int(p)
        if 0 <= pi < 7:
            mask[pi] = 1.0
    return mask


def compute_v4_context(
    *,
    piece_count: int,
    rem_bag_7bit: np.ndarray,
    b2b: int,
    incoming_garbage: float,
    garbage_timer_frames: float,
    opp_max_h: float,
    opp_garbage_h: float,
    opp_b2b: int,
    opp_pending: float,
    rules: GameRules = _DEFAULT_S2_RULES,
) -> np.ndarray:
    """Build the 23-dim v4_context vector identically for offline parsing and live 1v1 RL."""
    vec = np.zeros(V4_CONTEXT_DIM, dtype=np.float32)
    vec[0] = min(float(piece_count), 300.0) / 100.0
    vec[1 + (piece_count % 7)] = 1.0
    vec[8:15] = rem_bag_7bit[:7]

    # Season 2 B2B charging: surge fires when current_b2b > b2bcharge_at (b2b >= 5, UI B2B x4)
    # Also mark >= 4 threshold cleanly via continuous surge val + ready flag
    surge_ready = 1.0 if (rules.b2b_mode == "charging" and b2b > rules.b2bcharge_at) else 0.0
    surge_val = (
        math.floor((b2b - rules.b2bcharge_at + rules.b2bcharge_base) * rules.garbagemultiplier)
        if surge_ready > 0.5
        else 0.0
    )
    vec[15] = surge_ready
    vec[16] = min(float(surge_val), 20.0) / 20.0
    vec[17] = math.log1p(max(0.0, float(incoming_garbage))) / 3.0
    vec[18] = 1.0 if (incoming_garbage > 0.0 and garbage_timer_frames <= 20.0) else 0.0
    vec[19] = min(float(opp_max_h), 40.0) / 40.0
    vec[20] = min(float(opp_garbage_h), 40.0) / 40.0
    vec[21] = min(float(opp_b2b), 20.0) / 20.0
    vec[22] = min(float(opp_pending), 40.0) / 40.0
    return vec


def compute_cand_v4_features(
    *,
    candidates,
    current_b2b: int,
    before_max_h: float,
    before_holes: float,
    incoming_garbage: float,
    ready_incoming: float,
    piece_idx: int,
    total_sent_so_far: int,
    rules: GameRules = _DEFAULT_S2_RULES,
) -> np.ndarray:
    """Build [K, 10] candidate tactical features identically for FastCandidate & CandidateMove."""
    k = len(candidates)
    out = np.zeros((k, V4_CAND_DIM), dtype=np.float32)
    inc = max(0.0, float(incoming_garbage))
    rdy = max(0.0, float(ready_incoming))
    cap = float(rules.garbagecap)
    is_opener_cancel = (piece_idx + 1 <= rules.openerphase) and (inc >= float(total_sent_so_far))
    combo_block_rule = rules.garbageblocking == "combo blocking"

    for i, c in enumerate(candidates):
        lines = int(c.lines_cleared)
        spin = c.tspin_type
        gb_clr = int(getattr(c, "garbage_cleared", 0))
        surge = int(getattr(c, "surge_attack", 0))
        # FastCandidate stores attack_sent separate from surge_attack; CandidateMove sums them
        if hasattr(c, "total_attack"):
            total_atk = int(c.attack_sent) + surge
        else:
            total_atk = int(c.attack_sent)
        normal_atk = max(0, total_atk - surge)

        special_bonus = 1.0 if (
            rules.garbagespecialbonus and gb_clr > 0 and (lines >= 4 or spin is not None)
        ) else 0.0
        b2b_break = 1.0 if (current_b2b > 0 and lines > 0 and int(c.next_b2b) == 0) else 0.0

        # Exact Season 2 cancellation math
        cancel_budget = 0.0
        if total_atk > 0 and rules.garbageblocking != "none":
            cancel_budget = float(total_atk + math.floor((rules.cancelmultiplier - 1.0) * total_atk))
            if is_opener_cancel:
                cancel_budget += float(total_atk)
        cancel_amt = min(inc, cancel_budget)
        post_pending = max(0.0, inc - cancel_amt)

        # Ready garbage tanking vs combo blocking
        rdy_after_cancel = max(0.0, rdy - cancel_amt)
        blocked = combo_block_rule and (lines > 0 or normal_atk > 0 or surge > 0)
        if blocked:
            will_tank = 0.0
            cb_saved = min(cap, rdy_after_cancel)
        else:
            will_tank = min(cap, rdy_after_cancel)
            cb_saved = 0.0

        h_delta = float(c.board_height) - float(before_max_h)
        holes_delta = float(c.holes) - float(before_holes)

        out[i, 0] = gb_clr / 4.0
        out[i, 1] = special_bonus
        out[i, 2] = min(float(surge), 20.0) / 20.0
        out[i, 3] = b2b_break
        out[i, 4] = min(cancel_amt, 20.0) / 20.0
        out[i, 5] = min(post_pending, 40.0) / 40.0
        out[i, 6] = will_tank / 8.0
        out[i, 7] = cb_saved / 8.0
        out[i, 8] = max(-10.0, min(10.0, h_delta)) / 10.0
        out[i, 9] = max(-10.0, min(10.0, holes_delta)) / 10.0
    return out


def _v4_source_fingerprint() -> str:
    return f"s{FEATURE_SCHEMA_V4}r1"


def _is_target_player(player: dict, username: str, uid: Optional[str]) -> bool:
    if player.get("username", "").lower() == username:
        return True
    if uid and player.get("id") == uid:
        return True
    return False


def parse_match_to_v4_arrays(ttrm_path: str, username: str = "5han", role: str = "target") -> Tuple[dict, int]:
    """Parse one .ttrm file into complete schema-v3 + schema-v4 + round-outcome arrays.

    role='target' extracts `username` (e.g. 5han); role='opponent' extracts their X+ opponent
    (for strictly train-match-only universal Season 2 X+ pretraining).
    """
    from rl_env.fast_board import FastBoard, fast_generate_decision_candidates
    path = Path(ttrm_path)
    match_data = json.loads(path.read_bytes())
    match_id = str(match_data.get("id", path.stem))
    uname = username.lower()
    uid = KNOWN_PLAYER_UIDS.get(uname)
    rounds = match_data.get("replay", {}).get("rounds", [])

    encoded_rows: List[dict] = []
    meta_rows: List[dict] = []

    for rid, players in enumerate(rounds):
        target_p = next((p for p in players if _is_target_player(p, uname, uid)), None)
        if not target_p:
            continue
        opp_p = next((p for p in players if p is not target_p), None)
        if not opp_p:
            continue
        if role == "opponent":
            target_p, opp_p = opp_p, target_p

        try:
            target_sim, tr = _simulate(target_p["replay"])
            opp_sim, opr = _simulate(opp_p["replay"])
        except Exception:
            continue

        if not (tr.get("verified") and opr.get("verified")):
            continue

        # Round win/loss outcome (+1 win, -1 loss, 0 draw/unknown)
        t_alive = target_p.get("alive")
        o_alive = opp_p.get("alive")
        if t_alive is True and o_alive is False:
            r_win = 1.0
        elif t_alive is False and o_alive is True:
            r_win = -1.0
        elif opp_sim.topped_out and not target_sim.topped_out:
            r_win = 1.0
        elif target_sim.topped_out and not opp_sim.topped_out:
            r_win = -1.0
        else:
            r_win = 0.0

        # Reconstruct exact deterministic 7-bag sequence for remaining_bag_7bit
        op = target_sim.options
        bag_ref = BagGenerator(op.get("seed", 0), op.get("no_szo", False))
        n_pl = len(target_sim.placements)
        bag_seq = [int(bag_ref.next_piece()) for _ in range(n_pl + 16)]

        # Opponent timeline arrays for exact (opp_board, opp_b2b, opp_pending) lookup at frame
        opp_snap_times = [t for t, _ in opp_sim.snapshots]
        opp_pl_times = [p["lock_frame"] for p in opp_sim.placements]

        round_enc: List[dict] = []
        round_meta: List[dict] = []
        valid_round = True
        total_sent_running = 0

        for step_i, rec in enumerate(target_sim.placements):
            fr = rec["frame"]
            s_idx = max(0, bisect_right(opp_snap_times, fr) - 1)
            opp_board = opp_sim.snapshots[s_idx][1]

            # Opponent B2B & pending at this frame
            if opp_pl_times:
                op_idx = bisect_right(opp_pl_times, fr) - 1
                if op_idx >= 0:
                    opp_b2b = int(opp_sim.placements[op_idx]["next_b2b"])
                    opp_pending = float(opp_sim.placements[op_idx]["incoming_garbage"])
                else:
                    opp_b2b = 0
                    opp_pending = 0.0
            else:
                opp_b2b = 0
                opp_pending = 0.0

            # Generate exact matched candidates via FastBoard (verified bit-for-bit identical to engine.movegen)
            fb = FastBoard.from_grid(rec["board"].grid)
            rules = rec["rules"]
            fcands = fast_generate_decision_candidates(
                fb,
                int(rec["current_piece"]),
                int(rec["hold_piece"]),
                [int(p) for p in rec["next_queue"]],
                int(rec["b2b"]),
                int(rec["combo"]),
                rules=rules,
                can_hold=True,
                can_clutch=bool(rec["can_clutch"]),
            )
            tgt_idx = next(
                (
                    ci
                    for ci, c in enumerate(fcands)
                    if (c.piece, c.rot, c.x, c.y, c.hold_used, c.tspin_type)
                    == (int(rec["placed_piece"]), rec["rot"], rec["x"], rec["y"], rec["hold_used"], rec["tspin_type"])
                ),
                None,
            )
            if tgt_idx is None or not fcands:
                valid_round = False
                break

            # Build exact v3 fields from FastCandidate + raw boards
            k = len(fcands)
            hist = np.zeros((4, 4), dtype=np.int64)
            hist[:, 0] = 7
            h_steps = rec["history"][-4:]
            if h_steps:
                hist[: len(h_steps)] = h_steps

            cand_piece = np.empty(k, dtype=np.int64)
            cand_rot = np.empty(k, dtype=np.int64)
            cand_x = np.empty(k, dtype=np.int64)
            cand_y = np.empty(k, dtype=np.float32)
            cand_hold = np.empty((k, 1), dtype=np.float32)
            cand_feat = np.empty((k, 8), dtype=np.float32)
            cand_deltas = np.empty((k, 10), dtype=np.float32)
            spin_map = {"full": 1.0, "mini": 0.5, None: 0.0}
            for ci, c in enumerate(fcands):
                cand_piece[ci] = c.piece
                cand_rot[ci] = c.rot
                cand_x[ci] = c.phys_x
                cand_y[ci] = c.y
                cand_hold[ci, 0] = 1.0 if c.hold_used else 0.0
                cand_feat[ci, 0] = c.lines_cleared * 0.25
                cand_feat[ci, 1] = spin_map[c.tspin_type]
                cand_feat[ci, 2] = 1.0 if c.next_b2b > 0 else 0.0
                cand_feat[ci, 3] = (c.next_combo if c.next_combo > 0 else 0) * 0.05
                cand_feat[ci, 4] = (c.attack_sent + c.surge_attack) * 0.05
                cand_feat[ci, 5] = c.board_height * 0.025
                cand_feat[ci, 6] = c.holes * 0.0025
                cand_feat[ci, 7] = c.bumpiness / 360.0
                cand_deltas[ci] = c.col_deltas
            cand_deltas *= 0.025

            own_grid = np.asarray(rec["board"].grid, dtype=np.uint8)
            opp_grid = np.asarray(opp_board.grid, dtype=np.uint8)
            own_occ = (own_grid != 0)[None]
            opp_occ = (opp_grid != 0)[None]
            own_gb = (own_grid == 8)[None]
            opp_gb = (opp_grid == 8)[None]

            own_max_h = float(fb.max_height())
            own_holes = float(fb.holes_count())
            has_gb = bool(own_gb.any())

            opp_row_any = opp_occ[0].any(axis=1)
            opp_max_h = float(np.where(opp_row_any)[0][-1] + 1) if opp_row_any.any() else 0.0
            opp_gb_h = float(opp_gb[0].any(axis=1).sum())

            # Remaining 7-bag pieces: total drawn = step_i + 1 + int(hold != NONE)
            total_drawn = step_i + 1 + (1 if int(rec["hold_piece"]) != int(PieceType.NONE) else 0)
            rem = (7 - (total_drawn % 7)) % 7
            rem_pieces = bag_seq[total_drawn : total_drawn + rem] if rem > 0 else []
            rem_7bit = compute_remaining_bag_mask(rem_pieces)

            inc = float(rec["incoming_garbage"])
            gtimer = float(rec["garbage_timer"])
            # Estimate ready_incoming: when min timer <= 1 frame, treat pending as ready to tank
            rdy_inc = inc if (inc > 0.0 and gtimer <= 1.0) else 0.0

            v4_ctx = compute_v4_context(
                piece_count=step_i,
                rem_bag_7bit=rem_7bit,
                b2b=int(rec["b2b"]),
                incoming_garbage=inc,
                garbage_timer_frames=gtimer,
                opp_max_h=opp_max_h,
                opp_garbage_h=opp_gb_h,
                opp_b2b=opp_b2b,
                opp_pending=opp_pending,
                rules=rules,
            )
            cand_v4 = compute_cand_v4_features(
                candidates=fcands,
                current_b2b=int(rec["b2b"]),
                before_max_h=own_max_h,
                before_holes=own_holes,
                incoming_garbage=inc,
                ready_incoming=rdy_inc,
                piece_idx=step_i,
                total_sent_so_far=total_sent_running,
                rules=rules,
            )

            chosen_c = fcands[tgt_idx]
            chosen_v4 = cand_v4[tgt_idx]
            total_sent_running += max(0, int(chosen_c.attack_sent + chosen_c.surge_attack) - int(round(chosen_v4[4] * 20.0)))

            round_enc.append({
                "board": own_occ,
                "opp_board": opp_occ,
                "board_garbage": own_gb,
                "opp_board_garbage": opp_gb,
                "current_piece": np.int64(int(rec["current_piece"])),
                "hold_piece": np.int64(int(rec["hold_piece"])),
                "next_queue": np.asarray([int(p) for p in rec["next_queue"]], dtype=np.int64),
                "history": hist,
                "history_lengths": np.int64(len(h_steps)),
                "incoming_garbage": np.asarray([inc / 40.0, gtimer / 60.0], dtype=np.float32),
                "state_features": np.asarray([max(0, int(rec["combo"]) + 1) / 20.0, int(rec["b2b"]) / 20.0], dtype=np.float32),
                "v4_context": v4_ctx,
                "cand_piece": cand_piece,
                "cand_rot": cand_rot,
                "cand_x": cand_x,
                "cand_y": cand_y,
                "cand_hold_used": cand_hold,
                "cand_features": cand_feat,
                "cand_col_deltas": cand_deltas,
                "cand_v4_features": cand_v4,
                "target_idx": np.int64(tgt_idx),
            })
            round_meta.append({
                "piece_idx": step_i,
                "has_board_garbage": has_gb,
                "round_win": r_win,
                "round_steps_left": n_pl - 1 - step_i,
                "round_ids": rid,
                "frames": float(fr),
                "ready_incoming": rdy_inc,
                "opp_max_h_raw": opp_max_h,
                "opp_b2b_raw": opp_b2b,
                "opp_pending_raw": opp_pending,
                "target_garbage_cleared": int(chosen_c.garbage_cleared),
                "target_surge_attack": int(chosen_c.surge_attack),
                "target_cancel_amount": float(chosen_v4[4] * 20.0),
                "target_will_tank": float(chosen_v4[6] * 8.0),
                "target_combo_blocked": float(chosen_v4[7] * 8.0),
            })

        if valid_round and round_enc:
            encoded_rows.extend(round_enc)
            meta_rows.extend(round_meta)

    offsets = np.cumsum([0] + [len(e["cand_piece"]) for e in encoded_rows], dtype=np.int64)
    arrays = {
        "offsets": offsets,
        "group": np.asarray(match_id),
        "schema": np.int64(FEATURE_SCHEMA_V4),
    }
    if encoded_rows:
        for key in (*ENCODED_KEYS, *V4_EXTRA_KEYS):
            if key.startswith("cand_"):
                arrays[key] = np.concatenate([e[key] for e in encoded_rows])
            else:
                arrays[key] = np.stack([e[key] for e in encoded_rows])
        arrays["piece_idx"] = np.asarray([m["piece_idx"] for m in meta_rows], dtype=np.int32)
        arrays["has_board_garbage"] = np.asarray([m["has_board_garbage"] for m in meta_rows], dtype=np.bool_)
        arrays["round_win"] = np.asarray([m["round_win"] for m in meta_rows], dtype=np.float32)
        arrays["round_steps_left"] = np.asarray([m["round_steps_left"] for m in meta_rows], dtype=np.int32)
        arrays["round_ids"] = np.asarray([m["round_ids"] for m in meta_rows], dtype=np.int64)
        arrays["frames"] = np.asarray([m["frames"] for m in meta_rows], dtype=np.float64)
        arrays["ready_incoming"] = np.asarray([m["ready_incoming"] for m in meta_rows], dtype=np.float32)
        arrays["opp_max_h_raw"] = np.asarray([m["opp_max_h_raw"] for m in meta_rows], dtype=np.float32)
        arrays["opp_b2b_raw"] = np.asarray([m["opp_b2b_raw"] for m in meta_rows], dtype=np.int32)
        arrays["opp_pending_raw"] = np.asarray([m["opp_pending_raw"] for m in meta_rows], dtype=np.float32)
        arrays["target_garbage_cleared"] = np.asarray([m["target_garbage_cleared"] for m in meta_rows], dtype=np.int32)
        arrays["target_surge_attack"] = np.asarray([m["target_surge_attack"] for m in meta_rows], dtype=np.int32)
        arrays["target_cancel_amount"] = np.asarray([m["target_cancel_amount"] for m in meta_rows], dtype=np.float32)
        arrays["target_will_tank"] = np.asarray([m["target_will_tank"] for m in meta_rows], dtype=np.float32)
        arrays["target_combo_blocked"] = np.asarray([m["target_combo_blocked"] for m in meta_rows], dtype=np.float32)
    return arrays, len(encoded_rows)


def _worker_build_shard(task) -> Tuple[str, int, bool]:
    if len(task) == 4:
        ttrm_str, out_str, username, role = task
    else:
        ttrm_str, out_str, username = task
        role = "target"
    out_path = Path(out_str)
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as d:
            return Path(ttrm_str).name, int(len(d["offsets"]) - 1), True
    arrays, n = parse_match_to_v4_arrays(ttrm_str, username=username, role=role)
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(out_path)
    return Path(ttrm_str).name, n, False


def build_v4_cache_parallel(
    data_dir: str = "data/5han_expanded",
    cache_dir: str = "data/cache_v4",
    username: str = "5han",
    workers: int = 8,
    role: str = "target",
    exclude_match_ids: Optional[set] = None,
) -> List[Path]:
    """Build schema-v4 .npz shards in parallel across CPU workers (idempotent)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    fp = _v4_source_fingerprint()
    tag = username if role == "target" else f"{username}_opp"
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    if exclude_match_ids:
        paths = [p for p in paths if p.stem.replace("league_", "") not in exclude_match_ids]
    tasks = []
    out_paths = []
    for p in paths:
        chash = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        out_p = cache / f"{p.stem}-{tag}-v4-{chash}-{fp}.npz"
        out_paths.append(out_p)
        if not out_p.exists():
            tasks.append((str(p), str(out_p), username, role))

    if tasks:
        print(f"[v4 Cache ({role})] Parsing {len(tasks)}/{len(paths)} matches into {cache_dir} ({workers} workers)...", flush=True)
        total_new = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, (fname, n, _) in enumerate(ex.map(_worker_build_shard, tasks), start=1):
                total_new += n
                if idx % 15 == 0 or idx == len(tasks):
                    print(f"  [{idx:2d}/{len(tasks)}] parsed {fname} ({n} moves, cum={total_new})", flush=True)
    return out_paths


class CachedReplayDatasetV4(Dataset):
    """Dataset over schema-v4 .npz shards with optional training weights & round outcome labels."""

    def __init__(
        self,
        paths: List[Path],
        cache_dir: str = "data/cache_v4",
        username: str = "5han",
        workers: int = 8,
        include_meta: bool = False,
        role: str = "target",
    ):
        self.include_meta = include_meta
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        fp = _v4_source_fingerprint()
        tag = username if role == "target" else f"{username}_opp"

        # Build any missing shards in parallel first (reuse any existing v4 shard matching content hash)
        missing = []
        shard_paths = []
        for file in paths:
            chash = hashlib.sha256(Path(file).read_bytes()).hexdigest()[:12]
            existing = sorted(cache.glob(f"{Path(file).stem}-{tag}-v4-{chash}-*.npz"))
            if existing:
                sp = existing[0]
            else:
                sp = cache / f"{Path(file).stem}-{tag}-v4-{chash}-{fp}.npz"
                missing.append((str(file), str(sp), username, role))
            shard_paths.append(sp)
        if missing:
            print(f"[v4 Dataset] Building {len(missing)} missing v4 shards ({workers} workers)...", flush=True)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for _ in ex.map(_worker_build_shard, missing):
                    pass

        self.shards: List[dict] = []
        self.ends: List[int] = []
        self.groups: List[str] = []
        self.cache_paths = shard_paths
        count = 0
        for sp in shard_paths:
            with np.load(sp, allow_pickle=False) as archive:
                shard = {k: archive[k] for k in archive.files}
            if int(shard["schema"]) != FEATURE_SCHEMA_V4:
                raise ValueError(f"Expected schema v4 in {sp}, got {shard['schema']}")
            n = len(shard["offsets"]) - 1
            if n == 0:
                continue
            self.shards.append(shard)
            count += n
            self.ends.append(count)
            self.groups.extend([str(shard["group"])] * n)

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, idx: int) -> dict:
        if idx < 0:
            idx += len(self)
        s_idx = bisect_right(self.ends, idx)
        shard = self.shards[s_idx]
        local = idx - (self.ends[s_idx - 1] if s_idx else 0)
        lo, hi = int(shard["offsets"][local]), int(shard["offsets"][local + 1])

        item = {
            k: shard[k][lo:hi] if k.startswith("cand_") else shard[k][local]
            for k in (*ENCODED_KEYS, *V4_EXTRA_KEYS)
        }
        if self.include_meta:
            item["piece_idx"] = shard["piece_idx"][local]
            item["has_board_garbage"] = shard["has_board_garbage"][local]
            item["round_win"] = shard["round_win"][local]
            item["round_steps_left"] = shard["round_steps_left"][local]
        return item


def split_v4_with_reference(dataset: CachedReplayDatasetV4, reference: dict):
    """Apply the locked match-level Train/Val/Test split to a v4 dataset with exact sample-count checks."""
    groups = reference["splits"]
    val_ids = set(groups["validation"])
    test_ids = set(groups["test"])
    all_actual = set(dataset.groups)
    if not (val_ids <= all_actual and test_ids <= all_actual):
        raise ValueError("Held-out validation or test matches are missing from v4 dataset")
    train_ids = all_actual - val_ids - test_ids
    partitions = {"train": train_ids, "validation": val_ids, "test": test_ids}
    indices = {
        key: [i for i, g in enumerate(dataset.groups) if g in selected]
        for key, selected in partitions.items()
    }
    for key in ("validation", "test"):
        expected = reference.get("split_samples", {}).get(key)
        if expected is not None and len(indices[key]) != expected:
            raise ValueError(f"Split reference {key} count changed: expected {expected}, got {len(indices[key])}")
    return indices, {key: sorted(val) for key, val in partitions.items()}


def collate_v4_batch(batch: List[dict]) -> dict:
    """Collate schema-v4 (or mixed v3/v4) dicts into padded PyTorch tensors."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    k = max(len(s["cand_piece"]) for s in batch)
    out = {}
    float_board_keys = {"board", "opp_board", "board_garbage", "opp_board_garbage"}
    for key in batch[0]:
        if key.startswith("cand_"):
            first = np.asarray(batch[0][key])
            arr = np.zeros((len(batch), k, *first.shape[1:]), dtype=first.dtype)
            for i, s in enumerate(batch):
                arr[i, : len(s[key])] = s[key]
        else:
            arr = np.stack([s[key] for s in batch])
        t = torch.from_numpy(arr)
        out[key] = t.float() if key in float_board_keys else t
    out["cand_mask"] = torch.arange(k)[None] < torch.tensor([len(s["cand_piece"]) for s in batch])[:, None]
    if "target_idx" in out:
        if (out["target_idx"] < 0).all():
            del out["target_idx"]
        elif (out["target_idx"] < 0).any():
            raise ValueError("Cannot mix labeled and unlabeled decisions in a batch")
    return out


if __name__ == "__main__":
    import argparse
    import time

    p = argparse.ArgumentParser(description="Build schema-v4 parallel replay cache.")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    t0 = time.perf_counter()
    paths = build_v4_cache_parallel(args.data_dir, args.cache_dir, workers=args.workers)
    total = 0
    for sp in paths:
        with np.load(sp, allow_pickle=False) as d:
            total += len(d["offsets"]) - 1
    print(f"[v4 Cache] Done in {time.perf_counter()-t0:.1f}s | {len(paths)} matches | {total} verified v4 decisions", flush=True)
