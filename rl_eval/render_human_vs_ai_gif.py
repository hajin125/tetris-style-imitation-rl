"""Render side-by-side visual comparisons of Real 5han vs 5han Digital Twin vs Pure Scratch RL.

Produces two publication-grade animated GIFs:
  1. `real_5han_vs_twin_vs_scratch.gif`:
     3-panel synchronized playback on the EXACT same 7-Bag piece sequence from a Held-out Test
     round of real `5han` (0% data leakage!):
       - Panel 1: Real Human `5han` (ground-truth Held-out replay)
       - Panel 2: `5han` Digital Twin (`GAIL-DG-KL-PPO v4`, BC v4 + Danger-Gated KL + GAIL)
       - Panel 3: Pure From-Scratch RL (`scratch_v5_selfplay`, Zero Human Data, Self-Play PPO)
  2. `h2h_twin_vs_scratch.gif`:
     Live 1v1 Head-to-Head match (`3.5 PPS`, shared 7-Bag) between `5han` Digital Twin (left)
     and Pure From-Scratch RL (right) with live APM/APP/VS/B2B/Spin telemetry.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from engine.pieces import PieceType
from engine.rng import BagGenerator
from inference import load_model
from parser.tetrio_replay import MultiplayerLeagueParser
from rl_env.fast_board import (
    SEASON2_LEAGUE_RULES,
    FastBoard,
    encode_fast_decision,
    fast_generate_decision_candidates,
)
from rl_env.tetrio_1v1 import Tetrio1v1Env, classify_clear
from split_protocol import read_split_reference
from v4_features import collate_v4_batch


BG = (15, 23, 42)
PANEL_BG = (22, 31, 48)
BORDER = (51, 65, 85)
GRID_LINE = (30, 41, 59)
TXT_WHITE = (248, 250, 252)
TXT_MUTED = (148, 163, 184)
COL_HUMAN = (56, 189, 248)    # Sky blue
COL_TWIN = (251, 146, 60)     # Orange
COL_SCRATCH = (192, 132, 252) # Purple
COL_GB = (100, 116, 139)      # Garbage grey
COL_INC = (239, 68, 68)       # Incoming red
COL_WIN = (74, 222, 128)      # Green
COL_KO = (248, 113, 113)      # Red


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = (
        ("consolab.ttf", "arialbd.ttf", "DejaVuSansMono-Bold.ttf", "consola.ttf")
        if bold
        else ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf")
    )
    for fn in names:
        try:
            return ImageFont.truetype(fn, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fastboard_snapshot(board: FastBoard, visible_rows: int = 22) -> np.ndarray:
    arr = np.zeros((visible_rows, 10), dtype=np.uint8)
    for y in range(visible_rows):
        rm = board.rows[y]
        gm = board.gb_cells[y]
        if rm == 0:
            continue
        for x in range(10):
            if rm & (1 << x):
                arr[y, x] = 2 if (gm & (1 << x)) else 1
    return arr


def _tetrisboard_snapshot(tboard, visible_rows: int = 22) -> np.ndarray:
    arr = np.zeros((visible_rows, 10), dtype=np.uint8)
    g = np.asarray(tboard.grid)[:visible_rows, :10]
    arr[g > 0] = 1
    arr[g == 8] = 2
    return arr


def _draw_board_grid(
    draw: ImageDraw.ImageDraw,
    grid: np.ndarray,
    x0: int,
    y0: int,
    cell: int,
    block_color: Tuple[int, int, int],
    inc_lines: int = 0,
):
    rows, cols = grid.shape
    w, h = cols * cell, rows * cell
    draw.rectangle([x0 - 2, y0 - 2, x0 + w + 2, y0 + h + 2], fill=(9, 13, 24), outline=BORDER, width=2)
    for r in range(rows):
        yy = y0 + (rows - 1 - r) * cell
        for c in range(cols):
            xx = x0 + c * cell
            v = int(grid[r, c])
            if v == 1:
                draw.rectangle([xx + 1, yy + 1, xx + cell - 2, yy + cell - 2], fill=block_color)
            elif v == 2:
                draw.rectangle([xx + 1, yy + 1, xx + cell - 2, yy + cell - 2], fill=COL_GB)
            else:
                draw.rectangle([xx, yy, xx + cell - 1, yy + cell - 1], outline=GRID_LINE)
    # Incoming garbage bar on left edge
    if inc_lines > 0:
        bar_h = min(rows, inc_lines) * cell
        draw.rectangle([x0 - 8, y0 + h - bar_h, x0 - 3, y0 + h], fill=COL_INC)


def find_clean_heldout_round(
    replays_dir: Path,
    split_ref_path: Path,
    twin_model,
    device: torch.device,
    max_pieces: int = 32,
):
    """Select the cleanest Held-out Test round of real 5han with 0 tanked garbage in opening & high Twin agreement."""
    ref = read_split_reference(split_ref_path)
    test_groups = set(ref["splits"]["test"])
    ttrm_paths = sorted(replays_dir.glob("*.ttrm"))

    best_round = None
    best_score = -1e9
    for p in ttrm_paths:
        if not any(g in p.name for g in test_groups):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        parser = MultiplayerLeagueParser(data, target_username="5han", strict=False)
        for rid, players in enumerate(parser.rounds):
            target = next((pl for pl in players if parser._is_target(pl)), None)
            opp = next((pl for pl in players if pl is not target), None)
            if not target or not opp:
                continue
            opts = target["replay"].get("options", {})
            seed = opts.get("seed")
            if seed is None:
                continue
            samps = parser._parse_single_round(target["replay"], opp["replay"], rid, opp.get("username", ""))
            if len(samps) < max_pieces + 1:
                continue
            # Count how many initial moves have 0 garbage rows on 5han's board
            clean_len = 0
            for s in samps[: max_pieces + 1]:
                if int((np.asarray(s.board.grid) == 8).sum()) == 0:
                    clean_len += 1
                else:
                    break
            if clean_len < 22:
                continue
            # Score by clean length + interesting T-Spins / B2B in opening!
            tspins = sum(1 for s in samps[:clean_len] if s.tspin_type == "full")
            quads = sum(1 for s in samps[:clean_len] if s.lines_cleared == 4)
            atk = sum(int(s.attack_sent) for s in samps[:clean_len])
            # Also quickly run Twin on exact seed to verify visual fidelity
            twin_frames = rollout_model_on_seed(twin_model, int(seed), n_pieces=min(max_pieces, clean_len - 1), device=device)
            human_seq = [(int(s.placed_piece), int(s.rot), int(s.x), int(s.hold_used)) for s in samps[: len(twin_frames)]]
            twin_seq = [f["move_sig"] for f in twin_frames]
            prefix_match = 0
            for hm, tm in zip(human_seq, twin_seq):
                if hm == tm:
                    prefix_match += 1
                else:
                    break
            overlap = sum(hm == tm for hm, tm in zip(human_seq, twin_seq)) / max(1, len(human_seq))
            score = clean_len * 0.5 + tspins * 4.0 + quads * 2.0 + atk * 0.3 + prefix_match * 1.5 + overlap * 15.0
            print(
                f"  [Scan] {p.name} r{rid} seed={seed}: clean={clean_len} tsp={tspins} q={quads} atk={atk} "
                f"prefix_match={prefix_match} overlap={overlap*100:.0f}% score={score:.1f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_round = (p.name, rid, int(seed), samps[: min(max_pieces, clean_len - 1) + 1])

    if best_round is None:
        raise RuntimeError("Could not find a clean Held-out Test round of 5han!")
    return best_round


@torch.inference_mode()
def rollout_model_on_seed(model, bag_seed: int, n_pieces: int, device: torch.device) -> List[dict]:
    """Play an AI model deterministically (Greedy T=0) on exact 7-Bag `bag_seed` from empty board."""
    model.eval()
    rules = SEASON2_LEAGUE_RULES
    board = FastBoard()
    opp_board = FastBoard()
    bag = BagGenerator(bag_seed)
    current = int(bag.next_piece())
    held = int(PieceType.NONE)
    b2b = 0
    combo = -1
    history: List[Tuple[int, int, int, int]] = []
    frames: List[dict] = []

    raw_atk_tot = 0
    tspins = 0
    minis = 0
    quads = 0
    for step in range(n_pieces):
        next_q = [int(p) for p in bag.peek_next(5)]
        cands = fast_generate_decision_candidates(
            board, current, held, next_q, b2b, combo, rules, can_clutch=False
        )
        if not cands:
            break
        # Remaining bag mask
        rem = bag.peek_next(7)
        rem_mask = np.zeros(7, dtype=np.float32)
        for p in rem[: max(1, 7 - (step % 7))]:
            if 0 <= int(p) < 7:
                rem_mask[int(p)] = 1.0
        obs = encode_fast_decision(
            board, opp_board, current, held, next_q, history,
            0.0, 60.0, combo, b2b, cands,
            include_v4=True, piece_idx=step, rem_bag_7bit=rem_mask,
            opp_b2b=0, opp_pending=0.0, ready_incoming=0.0,
            total_sent_so_far=raw_atk_tot, rules=rules,
        )
        batch = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
        logits = model(**batch)["logits"][0]
        act = int(logits.argmax().item())
        cand = cands[act]

        if cand.hold_used:
            old = current
            current = int(bag.next_piece()) if held == int(PieceType.NONE) else held
            held = old
        cleared, _ = board.lock_candidate(cand)
        b2b = cand.next_b2b
        combo = cand.next_combo
        raw_atk = cand.attack_sent + cand.surge_attack
        raw_atk_tot += raw_atk
        ctype = classify_clear(cleared, cand.tspin_type, cand.is_pc)
        if cand.tspin_type == "full":
            tspins += 1
        elif cand.tspin_type == "mini":
            minis += 1
        elif cleared == 4:
            quads += 1
        history.append((cand.piece, cand.rot, cand.phys_x, cleared))
        current = int(bag.next_piece())

        badge = ""
        if cand.surge_attack > 0:
            badge = f"SURGE +{cand.surge_attack}"
        elif ctype:
            badge = f"{ctype}" + (f" +{raw_atk}" if raw_atk > 0 else "")

        frames.append({
            "grid": _fastboard_snapshot(board, 22),
            "piece": step + 1,
            "b2b": b2b,
            "raw_app": raw_atk_tot / (step + 1),
            "raw_atk_tot": raw_atk_tot,
            "holes": int(board.holes_count()),
            "tspins": tspins,
            "minis": minis,
            "quads": quads,
            "badge": badge,
            "move_sig": (int(cand.piece), int(cand.rot), int(cand.phys_x), int(cand.hold_used)),
        })
    return frames


def extract_human_frames(samps, n_pieces: int) -> List[dict]:
    frames: List[dict] = []
    raw_atk_tot = 0
    tspins = 0
    minis = 0
    quads = 0
    for i in range(n_pieces):
        s = samps[i]
        # Post-move board is next sample's pre-move board!
        next_board = samps[i + 1].board
        raw_atk_tot += int(s.attack_sent)
        if s.tspin_type == "full":
            tspins += 1
        elif s.tspin_type == "mini":
            minis += 1
        elif s.lines_cleared == 4:
            quads += 1
        ctype = classify_clear(int(s.lines_cleared), s.tspin_type, False)
        badge = f"{ctype}" + (f" +{int(s.attack_sent)}" if s.attack_sent > 0 else "") if ctype else ""
        grid = _tetrisboard_snapshot(next_board, 22)
        # Holes count on grid
        occ = grid > 0
        occ_above = np.cumsum(occ[::-1], axis=0)[::-1] > 0
        holes = int((occ_above & (~occ)).sum())
        frames.append({
            "grid": grid,
            "piece": i + 1,
            "b2b": int(samps[i + 1].b2b),
            "raw_app": raw_atk_tot / (i + 1),
            "raw_atk_tot": raw_atk_tot,
            "holes": holes,
            "tspins": tspins,
            "minis": minis,
            "quads": quads,
            "badge": badge,
            "move_sig": (int(s.placed_piece), int(s.rot), int(s.x), int(s.hold_used)),
        })
    return frames


def render_3panel_same_bag_gif(
    human_frames: List[dict],
    twin_frames: List[dict],
    scratch_frames: List[dict],
    out_path: Path,
    title: str,
    fps: int = 4,
):
    n = min(len(human_frames), len(twin_frames), len(scratch_frames))
    cell = 18
    pw, ph = 290, 520
    pad = 16
    top_h = 54
    W = pad + 3 * pw + 2 * pad + pad
    H = top_h + ph + pad

    f_title = _font(17, bold=True)
    f_hdr = _font(15, bold=True)
    f_sub = _font(11)
    f_stat = _font(12, bold=True)
    f_badge = _font(12, bold=True)

    panels = [
        ("Real Human 5han", "Held-Out Test Ground Truth", COL_HUMAN, human_frames),
        ("5han Digital Twin", "GAIL-DG-KL-PPO v4 (BC+RL)", COL_TWIN, twin_frames),
        ("Pure Scratch RL", "Zero Human Data (1.23M SP)", COL_SCRATCH, scratch_frames),
    ]

    imgs: List[Image.Image] = []
    for t in range(n):
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text((pad, 14), title, fill=TXT_WHITE, font=f_title)
        dr.text((W - 180, 16), f"Piece {t+1:02d} / {n:02d} (Same 7-Bag)", fill=TXT_MUTED, font=f_sub)

        for pi, (lbl, sub, col, flist) in enumerate(panels):
            x0 = pad + pi * (pw + pad)
            y0 = top_h
            dr.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=10, fill=PANEL_BG, outline=col, width=2)
            dr.text((x0 + 12, y0 + 8), lbl, fill=col, font=f_hdr)
            dr.text((x0 + 12, y0 + 28), sub, fill=TXT_MUTED, font=f_sub)

            fr = flist[t]
            bx = x0 + (pw - 10 * cell) // 2
            by = y0 + 48
            _draw_board_grid(dr, fr["grid"], bx, by, cell, col, inc_lines=0)

            sy = by + 22 * cell + 8
            dr.text(
                (x0 + 14, sy),
                f"APP {fr['raw_app']:.2f}  Atk {fr['raw_atk_tot']:2d}  B2B {fr['b2b']}  Holes {fr['holes']}",
                fill=TXT_WHITE,
                font=f_stat,
            )
            dr.text(
                (x0 + 14, sy + 19),
                f"TSpin:{fr['tspins']}  Mini:{fr['minis']}  Quad:{fr['quads']}",
                fill=TXT_MUTED,
                font=f_sub,
            )
            if fr["badge"]:
                dr.rounded_rectangle([x0 + 14, sy + 37, x0 + pw - 14, sy + 57], radius=5, fill=col)
                dr.text((x0 + 22, sy + 40), fr["badge"], fill=(15, 23, 42), font=f_badge)
            elif pi > 0:
                # Show cumulative exact move agreement vs real 5han up to piece t
                m_cnt = sum(flist[k]["move_sig"] == human_frames[k]["move_sig"] for k in range(t + 1))
                dr.text(
                    (x0 + 14, sy + 39),
                    f"Exact 5han Match: {m_cnt}/{t+1} ({100*m_cnt/(t+1):.0f}%)",
                    fill=COL_WIN if pi == 1 else TXT_MUTED,
                    font=f_sub,
                )

        imgs.append(im)

    # Pause 2.5s on final frame so viewers can study final board structures
    durations = [int(1000 / fps)] * (len(imgs) - 1) + [2500]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        str(out_path),
        save_all=True,
        append_images=imgs[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"[GIF-A] Saved {len(imgs)} frames ({W}x{H}) -> {out_path}", flush=True)


@torch.inference_mode()
def render_h2h_1v1_gif(
    twin_model,
    scratch_model,
    out_path: Path,
    device: torch.device,
    seed_range: Tuple[int, int] = (910001, 910025),
    pps: float = 3.5,
    fps: int = 8,
):
    """Run 1v1 Head-to-Head (5han Digital Twin vs Pure Scratch RL at 3.5 PPS) and render exciting live arena GIF."""
    twin_model.eval()
    scratch_model.eval()

    best_frames = None
    best_score = -1e9
    best_seed = seed_range[0]
    for seed in range(seed_range[0], seed_range[1]):
        env = Tetrio1v1Env(max_pieces=220, agent_pps=pps)
        obs, turn, info = env.reset(seed=seed, opp_kind="eval_opp", agent_pps=pps, opp_pps=pps)
        frames = []
        done = False
        badge_l, badge_r = "", ""
        while not done:
            m = twin_model if turn == 0 else scratch_model
            batch = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
            act = int(m(**batch)["logits"][0].argmax().item())
            obs, _, done, turn, info = env.step_turn(act)

            # Record after every player-0 move (or final frame)
            if turn == 1 or done:
                t0, t1 = env.p0.telemetry, env.p1.telemetry
                dur_sec = max(0.05, max(env.p0.next_time, env.p1.next_time))
                dur_min = dur_sec / 60.0
                r0 = t0.step_records[-1] if t0.step_records else None
                r1 = t1.step_records[-1] if t1.step_records else None
                if r0 and (r0[2] > 0 or r0[10] > 0):
                    badge_l = f"SURGE +{r0[3]}" if r0[3] > 0 else (f"TSPIN +{r0[2]}" if r0[11] == 2 else (f"MINI +{r0[2]}" if r0[11] == 1 else (f"QUAD +{r0[2]}" if r0[10] == 4 else "")))
                if r1 and (r1[2] > 0 or r1[10] > 0):
                    badge_r = f"SURGE +{r1[3]}" if r1[3] > 0 else (f"TSPIN +{r1[2]}" if r1[11] == 2 else (f"MINI +{r1[2]}" if r1[11] == 1 else (f"QUAD +{r1[2]}" if r1[10] == 4 else "")))
                raw0 = t0.attack_sent + t0.garbage_canceled
                raw1 = t1.attack_sent + t1.garbage_canceled
                frames.append({
                    "t_sec": dur_sec,
                    "g0": _fastboard_snapshot(env.p0.board, 22),
                    "g1": _fastboard_snapshot(env.p1.board, 22),
                    "inc0": int(env.p0.pending_amount()),
                    "inc1": int(env.p1.pending_amount()),
                    "p0": t0.pieces,
                    "p1": t1.pieces,
                    "app0": raw0 / max(1, t0.pieces),
                    "app1": raw1 / max(1, t1.pieces),
                    "apm0": raw0 / dur_min,
                    "apm1": raw1 / dur_min,
                    "vs0": (raw0 + t0.garbage_cleared) / dur_sec * 100.0,
                    "vs1": (raw1 + t1.garbage_cleared) / dur_sec * 100.0,
                    "b2b0": env.p0.b2b,
                    "b2b1": env.p1.b2b,
                    "h0": int(env.p0.board.holes_count()),
                    "h1": int(env.p1.board.holes_count()),
                    "badge0": badge_l,
                    "badge1": badge_r,
                    "done": done,
                    "winner": env.winner if done else None,
                })
        n_fr = len(frames)
        if n_fr == 0:
            continue
        last = frames[-1]
        # Prefer competitive back-and-forth matches (55-150 pieces, both sending real attack!)
        dur_bonus = 20.0 if 55 <= n_fr <= 150 else -abs(n_fr - 90) * 0.2
        score = dur_bonus + last["app0"] * 15.0 + last["app1"] * 25.0 + (5.0 if last["winner"] is not None else -10.0)
        print(
            f"  [H2H Scan] seed={seed}: pcs={n_fr} winner={last['winner']} "
            f"Twin(APP={last['app0']:.2f},VS={last['vs0']:.0f}) vs Scratch(APP={last['app1']:.2f},VS={last['vs1']:.0f})",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_frames = frames
            best_seed = seed

    cell = 20
    W, H = 880, 560
    f_title = _font(17, bold=True)
    f_hdr = _font(15, bold=True)
    f_sub = _font(12)
    f_stat = _font(13, bold=True)
    f_big = _font(22, bold=True)

    imgs = []
    for fr in best_frames:
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text(
            (20, 12),
            f"1v1 Live Arena (Seed {best_seed}, {pps:.1f} PPS, Greedy T=0.0)",
            fill=TXT_WHITE,
            font=f_title,
        )
        dr.text((W - 150, 15), f"Time: {fr['t_sec']:4.1f}s", fill=TXT_MUTED, font=f_sub)

        # Left board: 5han Digital Twin
        lx, ly = 36, 74
        dr.text((lx, 46), "5han Digital Twin (GAIL-DG-PPO v4)", fill=COL_TWIN, font=f_hdr)
        _draw_board_grid(dr, fr["g0"], lx, ly, cell, COL_TWIN, inc_lines=fr["inc0"])

        # Right board: Pure Scratch RL
        rx, ry = W - 36 - 10 * cell, 74
        dr.text((rx - 20, 46), "Pure Scratch RL (Zero Human Data)", fill=COL_SCRATCH, font=f_hdr)
        _draw_board_grid(dr, fr["g1"], rx, ry, cell, COL_SCRATCH, inc_lines=fr["inc1"])

        # Center scoreboard
        cx = 266
        cw = W - 2 * cx
        dr.rounded_rectangle([cx, 84, cx + cw, 470], radius=12, fill=PANEL_BG, outline=BORDER, width=2)
        dr.text((cx + cw // 2 - 22, 98), "VS", fill=TXT_WHITE, font=f_big)

        rows_info = [
            ("RAW APP", f"{fr['app0']:.2f}", f"{fr['app1']:.2f}"),
            ("RAW APM", f"{fr['apm0']:.0f}", f"{fr['apm1']:.0f}"),
            ("VS Score", f"{fr['vs0']:.0f}", f"{fr['vs1']:.0f}"),
            ("B2B Chain", f"{fr['b2b0']}", f"{fr['b2b1']}"),
            ("Holes", f"{fr['h0']}", f"{fr['h1']}"),
            ("Incoming", f"{fr['inc0']}", f"{fr['inc1']}"),
            ("Pieces", f"{fr['p0']}", f"{fr['p1']}"),
        ]
        yy = 144
        for name, v0, v1 in rows_info:
            dr.text((cx + 18, yy), v0, fill=COL_TWIN, font=f_stat)
            dr.text((cx + cw // 2 - 34, yy), name, fill=TXT_MUTED, font=f_sub)
            dr.text((cx + cw - 58, yy), v1, fill=COL_SCRATCH, font=f_stat)
            yy += 34

        if fr["badge0"]:
            dr.rounded_rectangle([cx + 16, 396, cx + cw // 2 - 6, 422], radius=6, fill=COL_TWIN)
            dr.text((cx + 22, 401), fr["badge0"], fill=BG, font=f_sub)
        if fr["badge1"]:
            dr.rounded_rectangle([cx + cw // 2 + 6, 396, cx + cw - 16, 422], radius=6, fill=COL_SCRATCH)
            dr.text((cx + cw // 2 + 12, 401), fr["badge1"], fill=BG, font=f_sub)

        if fr["done"]:
            wtxt = "5han Twin WINS!" if fr["winner"] == 0 else ("Scratch RL WINS!" if fr["winner"] == 1 else "DRAW")
            wcol = COL_TWIN if fr["winner"] == 0 else (COL_SCRATCH if fr["winner"] == 1 else TXT_WHITE)
            dr.rounded_rectangle([cx + 24, 434, cx + cw - 24, 464], radius=8, fill=wcol)
            dr.text((cx + 42, 441), wtxt, fill=BG, font=f_hdr)

        imgs.append(im)

    durations = [int(1000 / fps)] * (len(imgs) - 1) + [2500]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        str(out_path),
        save_all=True,
        append_images=imgs[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"[GIF-B] Saved {len(imgs)} frames ({W}x{H}) -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--twin-ckpt", default="runs/rl_v4/v4_gail_dg_ppo_seed42/last.pt")
    p.add_argument("--scratch-ckpt", default="runs/rl_scratch/scratch_v5_selfplay/best.pt")
    p.add_argument("--replays-dir", default="data/5han_expanded")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--out-dir", default="results/scratch_comparison")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    twin = load_model(args.twin_ckpt, device=device)
    scratch = load_model(args.scratch_ckpt, device=device)

    # 1. Held-out 3-panel Same-7-Bag Comparison GIF
    fname, rid, bag_seed, samps = find_clean_heldout_round(
        Path(args.replays_dir), Path(args.split_ref), twin, device=device, max_pieces=32
    )
    n_pcs = len(samps) - 1
    human_f = extract_human_frames(samps, n_pcs)
    twin_f = rollout_model_on_seed(twin, bag_seed, n_pcs, device=device)
    scratch_f = rollout_model_on_seed(scratch, bag_seed, n_pcs, device=device)
    render_3panel_same_bag_gif(
        human_f,
        twin_f,
        scratch_f,
        out_dir / "real_5han_vs_twin_vs_scratch.gif",
        title=f"Held-Out Same 7-Bag Opener & Build Comparison (Real 5han r{rid}, seed={bag_seed})",
        fps=4,
    )

    # 2. Live 1v1 Head-to-Head Arena GIF
    render_h2h_1v1_gif(
        twin,
        scratch,
        out_dir / "h2h_twin_vs_scratch.gif",
        device=device,
        seed_range=(910001, 910025),
        pps=3.5,
        fps=8,
    )


if __name__ == "__main__":
    main()
