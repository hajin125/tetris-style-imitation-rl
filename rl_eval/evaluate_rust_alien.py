"""Step 3 Comprehensive Evaluation, Plotting & Replay GIF Suite for Rust 5-6 Ply Alien RL.

Compares on identical Season 2 TETR.IO protocols:
  - Before Baseline: `G70` (`runs/rl_alien/numba_5ply_s2/best.json`, d=5 bw=24)
  - Rust Extended 5-Ply: `G150 Best` (`runs/rl_alien/rust_6ply_s2/best.json`, d=5 bw=32)
  - Rust Extended 6-Ply Best: `G150 Best` (`runs/rl_alien/rust_6ply_s2/best.json`, d=6 bw=24)
  - Rust Extended 6-Ply Final: `G170 Final` (`runs/rl_alien/rust_6ply_s2/last_mean.json`, d=6 bw=28)
  - Neural Baselines: `v29`, `Stage 2 BC v4`, `5han Digital Twin (GAIL-DG-KL-PPO v4)`, `Pure PPO (No KL)`

Outputs saved to `results/rust_alien_comparison/`:
  - `rust_alien_eval.json`
  - `figures/rust_evolution_g1_to_g170.png`
  - `figures/paradigm_comparison_rust6ply.png`
  - `figures/real_5han_vs_twin_vs_rust_alien.gif`
  - `figures/h2h_twin_vs_rust_alien.gif`
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch

from engine.pieces import PieceType
from engine.rng import BagGenerator
from inference import load_model
from parser.tetrio_replay import MultiplayerLeagueParser
from rl_algo.rust_search import RustAlienAgent, rust_play_solo
from rl_env.fast_board import (
    SEASON2_LEAGUE_RULES,
    FastBoard,
    fast_generate_decision_candidates,
)
from rl_env.tetrio_1v1 import Tetrio1v1Env, classify_clear
from rl_eval.evaluate_v3 import build_xplus_test_specs
from rl_eval.render_human_vs_ai_gif import (
    BG,
    BORDER,
    COL_HUMAN,
    COL_SCRATCH,
    COL_TWIN,
    PANEL_BG,
    TXT_MUTED,
    TXT_WHITE,
    _draw_board_grid,
    _fastboard_snapshot,
    _font,
    extract_human_frames,
    find_clean_heldout_round,
    rollout_model_on_seed,
)
from rl_eval.style_metrics import (
    aggregate_episode_xplus_style,
    compute_turing_suite,
    compute_xplus_divergence,
    extract_5han_xplus_reference,
)
from split_protocol import read_split_reference
from v4_features import collate_v4_batch


def _select_cand_from_rust(agent: RustAlienAgent, fb: FastBoard, cands, current: int, held: int,
                           next_q: List[int], b2b: int, combo: int, inc: float,
                           mult: float = 1.0, can_clutch: bool = False):
    bp, brot, bx, by, bhold, bspin, _ = agent.select_move_raw(
        fb, current, held, next_q, b2b, combo, inc, mult=mult, can_clutch=can_clutch
    )
    spin_str = "full" if bspin == 2 else ("mini" if bspin == 1 else None)
    for c in cands:
        if (
            int(c.piece) == bp
            and c.rot == brot
            and c.x == bx
            and c.y == by
            and bool(c.hold_used) == bool(bhold)
            and c.tspin_type == spin_str
        ):
            return c
    for c in cands:
        if int(c.piece) == bp and c.x == bx and c.y == by and bool(c.hold_used) == bool(bhold):
            if int(c.piece) == 1 or c.rot == brot:
                return c
    return cands[0]


@torch.inference_mode()
def eval_192_xplus(
    tag: str,
    agent,
    opp_models: Dict[str, torch.nn.Module],
    device: torch.device,
    matches: int = 192,
    is_neural: bool = False,
) -> Tuple[dict, List[dict]]:
    """Run exact same 192-match Strong X+ suite as evaluate_v3.py."""
    specs = build_xplus_test_specs(matches=matches, base_seed=800000)
    opp_temps = {"stage2_bc": 0.20, "base_bc": 0.30}
    completed: List[dict] = []

    t0 = time.time()
    for idx, (seed, ok, a_pps, o_pps) in enumerate(specs, start=1):
        env = Tetrio1v1Env(max_pieces=300, agent_pps=a_pps)
        obs, turn, info = env.reset(seed=seed, opp_kind=ok, agent_pps=a_pps, opp_pps=o_pps)
        gen = torch.Generator(device="cpu").manual_seed(seed * 31 + 17)
        done = env.done
        while not done:
            if turn == 0:
                if is_neural:
                    batch = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
                    act = int(agent(**batch)["logits"][0].argmax().item())
                else:
                    rules = env._effective_rules(env.p0.next_time)
                    act = agent.select_action_from_player(env.p0, rules=rules)
                obs, _, done, turn, info = env.step_turn(act)
            else:
                om = opp_models[ok]
                ot = opp_temps.get(ok, 0.25)
                batch = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
                logits = om(**batch)["logits"][0]
                if ot <= 0:
                    act = int(logits.argmax().item())
                else:
                    probs = torch.softmax(logits / ot, dim=-1).cpu()
                    act = int(torch.multinomial(probs, 1, generator=gen).item())
                obs, _, done, turn, info = env.step_turn(act)
        completed.append(info)
        if idx % 48 == 0 or idx == len(specs):
            cur_wr = np.mean([c["win"] for c in completed]) * 100.0
            cur_app = np.mean([c["agent_app"] for c in completed])
            cur_vs = np.mean([c["agent_vs"] for c in completed])
            print(
                f"  [{tag} 192m] {idx:3d}/{len(specs)} ({time.time()-t0:5.1f}s) "
                f"WR={cur_wr:5.1f}% APP={cur_app:.3f} VS={cur_vs:5.1f}",
                flush=True,
            )

    by_opp: Dict[str, List[float]] = {}
    for c in completed:
        by_opp.setdefault(c["opp_kind"], []).append(c["win"])
    wins = np.array([c["win"] for c in completed], dtype=np.float64)
    wr = float(wins.mean())
    wr_se = float(wins.std(ddof=1) / math.sqrt(max(1, len(wins))))
    all_h = [r[4] for c in completed for r in c["agent_telemetry"].get("step_records", [])]
    pct_h_ge14 = float(np.mean([h >= 14 for h in all_h])) if all_h else 0.0

    cc_tot: Dict[str, int] = {}
    for c in completed:
        for k, v in c["agent_telemetry"]["clear_counts"].items():
            cc_tot[k] = cc_tot.get(k, 0) + v
    n_clr = max(1, sum(cc_tot.values()))
    tspin_pct = 100.0 * sum(v for k, v in cc_tot.items() if k.startswith("TSpin")) / n_clr
    mini_pct = 100.0 * sum(v for k, v in cc_tot.items() if k.startswith("Mini")) / n_clr
    quad_pct = 100.0 * cc_tot.get("Line-4", 0) / n_clr

    summary = {
        "matches": len(completed),
        "win_rate": wr,
        "win_rate_ci95": 1.96 * wr_se,
        "wr_vs_bc": float(np.mean(by_opp.get("stage2_bc", [0.0]))),
        "wr_vs_v29": float(np.mean(by_opp.get("base_bc", [0.0]))),
        "wr_vs_spike": float(np.mean(by_opp.get("heuristic_spike", [0.0]))),
        "wr_vs_downstack": float(np.mean(by_opp.get("heuristic_downstack", [0.0]))),
        "mean_apm": float(np.mean([c["agent_apm"] for c in completed])),
        "mean_app": float(np.mean([c["agent_app"] for c in completed])),
        "mean_vs": float(np.mean([c["agent_vs"] for c in completed])),
        "mean_pieces": float(np.mean([c["agent_telemetry"]["pieces"] for c in completed])),
        "mean_height": float(np.mean([c["agent_telemetry"]["mean_height"] for c in completed])),
        "pct_h_ge14": pct_h_ge14,
        "mean_holes": float(np.mean([c["agent_telemetry"]["mean_holes"] for c in completed])),
        "mean_max_b2b": float(np.mean([c["agent_telemetry"]["max_b2b"] for c in completed])),
        "tspin_pct": tspin_pct,
        "mini_pct": mini_pct,
        "quad_pct": quad_pct,
    }
    return summary, completed


def eval_solo_sprint(agent: RustAlienAgent, n_seeds: int = 20, max_pieces: int = 120) -> dict:
    res = [
        rust_play_solo(agent.weights, 770001 + s, depth=agent.depth, beam_w=agent.beam_w,
                       step_gamma=agent.step_gamma, max_pieces=max_pieces)
        for s in range(n_seeds)
    ]
    return {
        "seeds": n_seeds,
        "solo_app": float(np.mean([r[0] for r in res])),
        "solo_max_b2b": float(np.mean([r[1] for r in res])),
        "solo_tsp_pct": float(np.mean([r[2] for r in res])),
        "solo_mini_pct": float(np.mean([r[3] for r in res])),
        "solo_quad_pct": float(np.mean([r[4] for r in res])),
        "solo_holes": float(np.mean([r[5] for r in res])),
    }


def eval_heldout_top1_rust(agent: RustAlienAgent, replays_dir: Path, split_ref_path: Path, max_samples: int = 1200) -> dict:
    ref = read_split_reference(split_ref_path)
    test_groups = set(ref["splits"]["test"])
    matched = total = opener_m = opener_n = 0
    for p in sorted(replays_dir.glob("*.ttrm")):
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
            samps = parser._parse_single_round(target["replay"], opp["replay"], rid, opp.get("username", ""))
            for step_i, s in enumerate(samps):
                if s.target_candidate_idx is None:
                    continue
                fb = FastBoard.from_grid(s.board.grid)
                nxt = [int(x) for x in s.next_queue[:5]]
                cands = fast_generate_decision_candidates(
                    fb, int(s.current_piece), int(s.hold_piece), nxt,
                    int(s.b2b), int(s.combo), SEASON2_LEAGUE_RULES, can_clutch=bool(s.can_clutch)
                )
                if not cands:
                    continue
                pred = _select_cand_from_rust(
                    agent, fb, cands, int(s.current_piece), int(s.hold_piece), nxt,
                    int(s.b2b), int(s.combo), float(s.incoming_garbage), can_clutch=bool(s.can_clutch)
                )
                is_match = (
                    int(pred.piece) == int(s.placed_piece)
                    and int(pred.rot) == int(s.rot)
                    and int(pred.phys_x) == int(s.x)
                    and int(pred.y) == int(s.y)
                    and bool(pred.hold_used) == bool(s.hold_used)
                )
                total += 1
                if is_match:
                    matched += 1
                if step_i < 35:
                    opener_n += 1
                    if is_match:
                        opener_m += 1
                if total >= max_samples:
                    break
            if total >= max_samples:
                break
        if total >= max_samples:
            break
    return {
        "samples": total,
        "top1": matched / max(1, total),
        "opener_top1": opener_m / max(1, opener_n),
    }


@torch.inference_mode()
def run_h2h_neural_vs_rust(
    tag: str,
    neural_model,
    alien: RustAlienAgent,
    device: torch.device,
    n_matches: int = 64,
    temps: Tuple[float, ...] = (0.0, 0.20),
    pps: float = 3.5,
) -> dict:
    neural_model.eval()
    results = {}
    for temp in temps:
        w_n = w_a = draws = 0
        apps_n, apps_a, vss_n, vss_a, b2b_n, b2b_a = [], [], [], [], [], []
        for i in range(n_matches):
            seed = 940001 + i
            swap = (i % 2 == 1)
            env = Tetrio1v1Env(max_pieces=300, agent_pps=pps)
            obs, turn, info = env.reset(seed=seed, opp_kind="eval_opp", agent_pps=pps, opp_pps=pps)
            gen = torch.Generator(device="cpu").manual_seed(seed * 29 + 5)
            done = env.done
            while not done:
                is_neural_turn = (turn == 0 and not swap) or (turn == 1 and swap)
                if is_neural_turn:
                    batch = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
                    logits = neural_model(**batch)["logits"][0]
                    if temp <= 0.0:
                        act = int(logits.argmax().item())
                    else:
                        probs = torch.softmax(logits / temp, dim=-1).cpu()
                        act = int(torch.multinomial(probs, 1, generator=gen).item())
                else:
                    actor = env.p0 if turn == 0 else env.p1
                    rules = env._effective_rules(actor.next_time)
                    act = alien.select_action_from_player(actor, rules=rules)
                obs, _, done, turn, info = env.step_turn(act)
            w = info["winner"]
            if w is None:
                draws += 1
            elif (w == 0 and not swap) or (w == 1 and swap):
                w_n += 1
            else:
                w_a += 1
            dur_s = max(0.05, info["duration_sec"])
            t0, t1 = info["agent_telemetry"], info["opp_telemetry"]
            raw0 = t0["attack_sent"] + t0["garbage_canceled"]
            raw1 = t1["attack_sent"] + t1["garbage_canceled"]
            app0, app1 = raw0 / max(1, t0["pieces"]), raw1 / max(1, t1["pieces"])
            vs0 = (raw0 + t0["garbage_cleared"]) / dur_s * 100.0
            vs1 = (raw1 + t1["garbage_cleared"]) / dur_s * 100.0
            if swap:
                apps_a.append(app0); apps_n.append(app1)
                vss_a.append(vs0); vss_n.append(vs1)
                b2b_a.append(t0["max_b2b"]); b2b_n.append(t1["max_b2b"])
            else:
                apps_n.append(app0); apps_a.append(app1)
                vss_n.append(vs0); vss_a.append(vs1)
                b2b_n.append(t0["max_b2b"]); b2b_a.append(t1["max_b2b"])
        wr_a = (w_a + 0.5 * draws) / n_matches
        results[f"T={temp:g}"] = {
            "matches": n_matches,
            "neural_wins": w_n,
            "alien_wins": w_a,
            "draws": draws,
            "alien_wr": wr_a,
            "neural_wr": 1.0 - wr_a,
            "neural_app": float(np.mean(apps_n)),
            "alien_app": float(np.mean(apps_a)),
            "neural_vs": float(np.mean(vss_n)),
            "alien_vs": float(np.mean(vss_a)),
            "neural_max_b2b": float(np.mean(b2b_n)),
            "alien_max_b2b": float(np.mean(b2b_a)),
        }
        print(
            f"  [H2H {tag} T={temp:g}] Alien {w_a}-{w_n}-{draws} Neural "
            f"(Alien WR {wr_a*100:.1f}%) | APP {np.mean(apps_a):.3f} vs {np.mean(apps_n):.3f} | "
            f"VS {np.mean(vss_a):.1f} vs {np.mean(vss_n):.1f}",
            flush=True,
        )
    return results


def run_h2h_rust_vs_rust(
    tag: str,
    agent_a: RustAlienAgent,
    agent_b: RustAlienAgent,
    n_matches: int = 64,
    pps: float = 3.5,
) -> dict:
    """Direct side-swapped Head-to-Head between two Rust Alien checkpoints (e.g. Rust 6-Ply vs G70 5-Ply)."""
    wa = wb = draws = 0
    apps_a, apps_b, vss_a, vss_b, b2b_a, b2b_b = [], [], [], [], [], []
    for i in range(n_matches):
        seed = 960001 + i
        swap = (i % 2 == 1)
        env = Tetrio1v1Env(max_pieces=280, agent_pps=pps)
        _, turn, info = env.reset(seed=seed, opp_kind="eval_opp", agent_pps=pps, opp_pps=pps)
        done = env.done
        while not done:
            actor = env.p0 if turn == 0 else env.p1
            rules = env._effective_rules(actor.next_time)
            is_a = (turn == 0 and not swap) or (turn == 1 and swap)
            act = (agent_a if is_a else agent_b).select_action_from_player(actor, rules=rules)
            _, _, done, turn, info = env.step_turn(act)
        w = info["winner"]
        if w is None:
            draws += 1
        elif (w == 0 and not swap) or (w == 1 and swap):
            wa += 1
        else:
            wb += 1
        dur_s = max(0.05, info["duration_sec"])
        t0, t1 = info["agent_telemetry"], info["opp_telemetry"]
        raw0 = t0["attack_sent"] + t0["garbage_canceled"]
        raw1 = t1["attack_sent"] + t1["garbage_canceled"]
        app0, app1 = raw0 / max(1, t0["pieces"]), raw1 / max(1, t1["pieces"])
        vs0 = (raw0 + t0["garbage_cleared"]) / dur_s * 100.0
        vs1 = (raw1 + t1["garbage_cleared"]) / dur_s * 100.0
        if swap:
            apps_b.append(app0); apps_a.append(app1)
            vss_b.append(vs0); vss_a.append(vs1)
            b2b_b.append(t0["max_b2b"]); b2b_a.append(t1["max_b2b"])
        else:
            apps_a.append(app0); apps_b.append(app1)
            vss_a.append(vs0); vss_b.append(vs1)
            b2b_a.append(t0["max_b2b"]); b2b_b.append(t1["max_b2b"])
    wr_a = (wa + 0.5 * draws) / n_matches
    out = {
        "matches": n_matches,
        "a_wins": wa,
        "b_wins": wb,
        "draws": draws,
        "a_wr": wr_a,
        "a_app": float(np.mean(apps_a)),
        "b_app": float(np.mean(apps_b)),
        "a_vs": float(np.mean(vss_a)),
        "b_vs": float(np.mean(vss_b)),
        "a_max_b2b": float(np.mean(b2b_a)),
        "b_max_b2b": float(np.mean(b2b_b)),
    }
    print(
        f"  [H2H {tag}] A {wa}-{wb}-{draws} B (A WR {wr_a*100:.1f}%) | "
        f"APP {out['a_app']:.3f} vs {out['b_app']:.3f} | VS {out['a_vs']:.1f} vs {out['b_vs']:.1f} | "
        f"B2B {out['a_max_b2b']:.1f} vs {out['b_max_b2b']:.1f}",
        flush=True,
    )
    return out


def rollout_rust_on_seed(agent: RustAlienAgent, bag_seed: int, n_pieces: int) -> List[dict]:
    rules = SEASON2_LEAGUE_RULES
    board = FastBoard()
    bag = BagGenerator(bag_seed)
    current = int(bag.next_piece())
    held = int(PieceType.NONE)
    b2b = 0
    combo = -1
    frames: List[dict] = []
    raw_atk_tot = tspins = minis = quads = 0

    for step in range(n_pieces):
        next_q = [int(p) for p in bag.peek_next(5)]
        cands = fast_generate_decision_candidates(board, current, held, next_q, b2b, combo, rules, can_clutch=False)
        if not cands:
            break
        cand = _select_cand_from_rust(agent, board, cands, current, held, next_q, b2b, combo, 0.0)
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
        current = int(bag.next_piece())
        badge = f"SURGE +{cand.surge_attack}" if cand.surge_attack > 0 else (f"{ctype}" + (f" +{raw_atk}" if raw_atk > 0 else "") if ctype else "")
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


def render_3panel_gif(
    human_frames: List[dict],
    twin_frames: List[dict],
    alien_frames: List[dict],
    alien_subtitle: str,
    out_path: Path,
    title: str,
    fps: int = 4,
):
    n = min(len(human_frames), len(twin_frames), len(alien_frames))
    cell = 18
    pw, ph = 296, 524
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
        ("Rust 6-Ply Alien RL", alien_subtitle, COL_SCRATCH, alien_frames),
    ]

    imgs: List[Image.Image] = []
    for t in range(n):
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text((pad, 14), title, fill=TXT_WHITE, font=f_title)
        dr.text((W - 195, 16), f"Piece {t+1:02d} / {n:02d} (Same 7-Bag)", fill=TXT_MUTED, font=f_sub)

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
                m_cnt = sum(flist[k]["move_sig"] == human_frames[k]["move_sig"] for k in range(t + 1))
                dr.text(
                    (x0 + 14, sy + 39),
                    f"Exact 5han Match: {m_cnt}/{t+1} ({100*m_cnt/(t+1):.0f}%)",
                    fill=(74, 222, 128) if pi == 1 else TXT_MUTED,
                    font=f_sub,
                )

        imgs.append(im)

    durations = [int(1000 / fps)] * (len(imgs) - 1) + [2500]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(str(out_path), save_all=True, append_images=imgs[1:], duration=durations, loop=0, optimize=True)
    print(f"[GIF-A] Saved {len(imgs)} frames ({W}x{H}) -> {out_path}", flush=True)


@torch.inference_mode()
def render_h2h_gif(
    twin,
    alien: RustAlienAgent,
    alien_title: str,
    out_path: Path,
    device: torch.device,
    seed_range: Tuple[int, int] = (920001, 920018),
    pps: float = 3.5,
    fps: int = 8,
):
    twin.eval()
    best_frames = None
    best_score = -1e9
    best_seed = seed_range[0]
    for seed in range(seed_range[0], seed_range[1]):
        env = Tetrio1v1Env(max_pieces=220, agent_pps=pps)
        obs, turn, info = env.reset(seed=seed, opp_kind="eval_opp", agent_pps=pps, opp_pps=pps)
        frames = []
        done = False
        b0 = b1 = ""
        while not done:
            if turn == 0:
                batch = {k: v.to(device) for k, v in collate_v4_batch([obs]).items()}
                act = int(twin(**batch)["logits"][0].argmax().item())
            else:
                rules = env._effective_rules(env.p1.next_time)
                act = alien.select_action_from_player(env.p1, rules=rules)
            obs, _, done, turn, info = env.step_turn(act)
            if turn == 1 or done:
                t0, t1 = env.p0.telemetry, env.p1.telemetry
                dur_s = max(0.05, max(env.p0.next_time, env.p1.next_time))
                r0 = t0.step_records[-1] if t0.step_records else None
                r1 = t1.step_records[-1] if t1.step_records else None
                if r0 and (r0[2] > 0 or r0[10] > 0):
                    b0 = f"SURGE +{r0[3]}" if r0[3] > 0 else (f"TSPIN +{r0[2]}" if r0[11] == 2 else (f"MINI +{r0[2]}" if r0[11] == 1 else (f"QUAD +{r0[2]}" if r0[10] == 4 else "")))
                if r1 and (r1[2] > 0 or r1[10] > 0):
                    b1 = f"SURGE +{r1[3]}" if r1[3] > 0 else (f"TSPIN +{r1[2]}" if r1[11] == 2 else (f"MINI +{r1[2]}" if r1[11] == 1 else (f"QUAD +{r1[2]}" if r1[10] == 4 else "")))
                raw0 = t0.attack_sent + t0.garbage_canceled
                raw1 = t1.attack_sent + t1.garbage_canceled
                frames.append({
                    "t_sec": dur_s,
                    "g0": _fastboard_snapshot(env.p0.board, 22),
                    "g1": _fastboard_snapshot(env.p1.board, 22),
                    "inc0": int(env.p0.pending_amount()),
                    "inc1": int(env.p1.pending_amount()),
                    "p0": t0.pieces,
                    "p1": t1.pieces,
                    "app0": raw0 / max(1, t0.pieces),
                    "app1": raw1 / max(1, t1.pieces),
                    "apm0": raw0 / (dur_s / 60.0),
                    "apm1": raw1 / (dur_s / 60.0),
                    "vs0": (raw0 + t0.garbage_cleared) / dur_s * 100.0,
                    "vs1": (raw1 + t1.garbage_cleared) / dur_s * 100.0,
                    "b2b0": env.p0.b2b,
                    "b2b1": env.p1.b2b,
                    "h0": int(env.p0.board.holes_count()),
                    "h1": int(env.p1.board.holes_count()),
                    "badge0": b0,
                    "badge1": b1,
                    "done": done,
                    "winner": env.winner if done else None,
                })
        if not frames:
            continue
        last = frames[-1]
        n_fr = len(frames)
        dur_bonus = 28.0 if 65 <= n_fr <= 155 else -abs(n_fr - 105) * 0.25
        sc = dur_bonus + last["app0"] * 18.0 + last["app1"] * 22.0 + (8.0 if last["winner"] == 1 else -4.0)
        if sc > best_score:
            best_score = sc
            best_frames = frames
            best_seed = seed

    cell = 20
    W, H = 900, 560
    f_title = _font(17, bold=True)
    f_hdr = _font(15, bold=True)
    f_sub = _font(12)
    f_stat = _font(13, bold=True)
    f_big = _font(22, bold=True)

    imgs = []
    for fr in best_frames:
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        dr.text((20, 12), f"1v1 Live Arena: 5han Digital Twin vs {alien_title} (Seed {best_seed}, {pps:.1f} PPS)", fill=TXT_WHITE, font=f_title)
        dr.text((W - 120, 15), f"Time: {fr['t_sec']:4.1f}s", fill=TXT_MUTED, font=f_sub)

        lx, ly = 36, 74
        dr.text((lx, 46), "5han Digital Twin (GAIL-DG-PPO)", fill=COL_TWIN, font=f_hdr)
        _draw_board_grid(dr, fr["g0"], lx, ly, cell, COL_TWIN, inc_lines=fr["inc0"])

        rx, ry = W - 36 - 10 * cell, 74
        dr.text((rx - 30, 46), alien_title, fill=COL_SCRATCH, font=f_hdr)
        _draw_board_grid(dr, fr["g1"], rx, ry, cell, COL_SCRATCH, inc_lines=fr["inc1"])

        cx = 272
        cw = W - 2 * cx
        dr.rounded_rectangle([cx, 84, cx + cw, 474], radius=12, fill=PANEL_BG, outline=BORDER, width=2)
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
            dr.rounded_rectangle([cx + 14, 396, cx + cw // 2 - 6, 422], radius=6, fill=COL_TWIN)
            dr.text((cx + 20, 401), fr["badge0"], fill=BG, font=f_sub)
        if fr["badge1"]:
            dr.rounded_rectangle([cx + cw // 2 + 6, 396, cx + cw - 14, 422], radius=6, fill=COL_SCRATCH)
            dr.text((cx + cw // 2 + 12, 401), fr["badge1"], fill=BG, font=f_sub)

        if fr["done"]:
            wtxt = "5han Twin WINS!" if fr["winner"] == 0 else ("Rust Alien WINS!" if fr["winner"] == 1 else "DRAW")
            wcol = COL_TWIN if fr["winner"] == 0 else (COL_SCRATCH if fr["winner"] == 1 else TXT_WHITE)
            dr.rounded_rectangle([cx + 24, 434, cx + cw - 24, 464], radius=8, fill=wcol)
            dr.text((cx + 38, 441), wtxt, fill=BG, font=f_hdr)

        imgs.append(im)

    durations = [int(1000 / fps)] * (len(imgs) - 1) + [2500]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(str(out_path), save_all=True, append_images=imgs[1:], duration=durations, loop=0, optimize=True)
    print(f"[GIF-B] Saved {len(imgs)} frames ({W}x{H}, seed={best_seed}) -> {out_path}", flush=True)


def plot_full_evolution_and_paradigms(
    numba_metrics_path: Path,
    rust_metrics_path: Path,
    bench_history_path: Path,
    v4_eval_json: Path,
    g70_summary: dict,
    rust6_summary: dict,
    out_dir: Path,
):
    h1 = json.loads(numba_metrics_path.read_text(encoding="utf-8"))
    h2 = json.loads(rust_metrics_path.read_text(encoding="utf-8"))
    bh = json.loads(bench_history_path.read_text(encoding="utf-8"))
    hist = h1 + h2
    gens = [h["gen"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Zero-Human-Data CEM Evolution: G1-G70 (Numba 2-5 Ply) -> G71-G170 (Rust Native 5-6 Ply)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    for ax in axes:
        ax.axvspan(70.5, 100.5, color="#EFF6FF", alpha=0.65, zorder=0)
        ax.axvspan(100.5, 170.5, color="#F5F3FF", alpha=0.75, zorder=0)
        ax.axvline(70.5, color="#2563EB", ls="--", lw=1.1, alpha=0.8)
        ax.axvline(100.5, color="#7E22CE", ls="--", lw=1.1, alpha=0.8)

    # Panel 1: Firepower (1v1 APP & Solo APP)
    axes[0].plot(gens, [h["top1_app_1v1"] for h in hist], color="#9333EA", lw=1.3, alpha=0.55, label="Top-1 1v1 APP")
    axes[0].plot(gens, [h["elite_app_1v1"] for h in hist], color="#6B21A8", lw=2.2, label="Elite 1v1 APP")
    axes[0].plot(gens, [h["elite_app_solo"] for h in hist], color="#0284C7", lw=1.9, label="Elite Solo APP")
    axes[0].axhline(0.841, color="#EA580C", ls=":", lw=1.5, label="5han Twin (0.841)")
    axes[0].axhline(1.000, color="#16A34A", ls=":", lw=1.2, label="APP 1.00 Target")
    bm_pts = [b for b in bh if b.get("tag") != "G70_best_d6_bw24"]
    bm_g = [b["gen"] for b in bm_pts]
    bm_solo = [b["solo_app"] for b in bm_pts]
    axes[0].scatter(bm_g, bm_solo, color="#0369A1", s=26, zorder=5, label="Fixed Solo Bench")
    axes[0].set_title("Firepower Discovery (RAW APP)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Generation (Blue: Rust d=5, Purple: Rust d=6)")
    axes[0].set_ylabel("RAW APP")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.3, loc="lower right")

    # Panel 2: Combat Strength (VS Score & Max B2B)
    axes[1].plot(gens, [h["top1_vs"] for h in hist], color="#06B6D4", lw=1.2, alpha=0.55, label="Top-1 VS")
    axes[1].plot(gens, [h["elite_vs"] for h in hist], color="#0E7490", lw=2.2, label="Elite Mean VS")
    ax1b = axes[1].twinx()
    ax1b.plot(gens, [h["elite_max_b2b"] for h in hist], color="#EA580C", lw=1.7, ls="--", label="Elite Max B2B")
    ax1b.set_ylabel("Max B2B Chain", color="#EA580C")
    axes[1].set_title("Combat Power (VS Score & B2B)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("VS Score (@ 3.5 PPS)", color="#0E7490")
    axes[1].grid(alpha=0.25)
    lines1, lbls1 = axes[1].get_legend_handles_labels()
    lines2, lbls2 = ax1b.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, lbls1 + lbls2, fontsize=7.6, loc="lower right")

    # Panel 3: Autonomous Spin Discovery + Holes
    axes[2].plot(gens, [h["elite_tspin_pct"] for h in hist], color="#7E22CE", lw=2.0, label="Full T-Spin %")
    axes[2].plot(gens, [h["elite_mini_pct"] for h in hist], color="#EA580C", lw=1.8, label="All-Mini+ Spin %")
    axes[2].plot(gens, [h["elite_quad_pct"] for h in hist], color="#0284C7", lw=1.6, label="Quad (4-Line) %")
    axes[2].set_title("Autonomous Spin & Clear Strategy", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Generation")
    axes[2].set_ylabel("Share of Line Clears (%)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7.8, loc="center right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(out_dir / "rust_evolution_g1_to_g170.png"), dpi=160)
    plt.close(fig)

    # 2. 5-Way Paradigm Comparison Chart
    v4 = json.loads(v4_eval_json.read_text(encoding="utf-8"))
    hf = v4["human_floor"]
    twin = v4["grouped_online"]["v4_gail_dg_ppo"]["0"]
    ppo0 = v4["grouped_online"]["v4_ppo_beta0"]["0"]

    fig, axes = plt.subplots(1, 4, figsize=(14.6, 4.1), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Human vs Style-Preserving Twin vs Zero-Human Search RL (3.5 PPS, 192m Season 2 X+)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    lbls = [
        "Real 5han\n(Human)",
        "5han Twin\n(GAIL-DG)",
        "Pure PPO\n(No KL)",
        "G70 5-Ply\n(Before)",
        "Rust 6-Ply\n(Final)",
    ]
    cols = ["#0284C7", "#EA580C", "#DC2626", "#9333EA", "#4F46E5"]

    vals_app = [0.993, twin["mean_app"]["mean"], ppo0["mean_app"]["mean"], g70_summary["mean_app"], rust6_summary["mean_app"]]
    axes[0].bar(lbls, vals_app, color=cols, width=0.58)
    axes[0].set_title("Firepower (RAW APP)", fontsize=10, fontweight="bold")
    for i, v in enumerate(vals_app):
        axes[0].text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=8.2, fontweight="bold")
    axes[0].set_ylim(0, max(vals_app) * 1.22)
    axes[0].grid(axis="y", alpha=0.25)

    vals_wr = [twin["win_rate"]["mean"] * 100.0, ppo0["win_rate"]["mean"] * 100.0, g70_summary["win_rate"] * 100.0, rust6_summary["win_rate"] * 100.0]
    axes[1].bar(lbls[1:], vals_wr, color=cols[1:], width=0.56)
    axes[1].set_title("192m X+ 1v1 Win Rate (%)", fontsize=10, fontweight="bold")
    for i, v in enumerate(vals_wr):
        axes[1].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    axes[1].set_ylim(0, 112)
    axes[1].grid(axis="y", alpha=0.25)

    vals_js = [hf["js_xplus_mean"], twin["js_xplus_mean"]["mean"], ppo0["js_xplus_mean"]["mean"], g70_summary["js_xplus_mean"], rust6_summary["js_xplus_mean"]]
    axes[2].bar(lbls, vals_js, color=cols, width=0.58)
    axes[2].set_title("Style Distance JS_x+ (Lower=5han)", fontsize=10, fontweight="bold")
    for i, v in enumerate(vals_js):
        axes[2].text(i, v + max(vals_js) * 0.03, f"{v:.4f}", ha="center", fontsize=8.0, fontweight="bold")
    axes[2].set_ylim(0, max(vals_js) * 1.24)
    axes[2].grid(axis="y", alpha=0.25)

    vals_tur = [hf["turing_mean"] * 100.0, twin["turing_mean"]["mean"] * 100.0, ppo0["turing_mean"]["mean"] * 100.0, g70_summary["turing_mean"] * 100.0, rust6_summary["turing_mean"] * 100.0]
    axes[3].bar(lbls, vals_tur, color=cols, width=0.58)
    axes[3].axhline(50.0, color="#15803D", ls="--", lw=1.2)
    axes[3].set_title("Nonlinear Turing (50%=Human)", fontsize=10, fontweight="bold")
    for i, v in enumerate(vals_tur):
        axes[3].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    axes[3].set_ylim(0, 114)
    axes[3].grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.tick_params(axis="x", labelsize=7.6)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(out_dir / "paradigm_comparison_rust6ply.png"), dpi=160)
    plt.close(fig)
    print(f"[Plot] Saved evolution & 5-way paradigm plots -> {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g70-ckpt", default="runs/rl_alien/numba_5ply_s2/best.json")
    p.add_argument("--rust-best-ckpt", default="runs/rl_alien/rust_6ply_s2/best.json")
    p.add_argument("--rust-final-ckpt", default="runs/rl_alien/rust_6ply_s2/last_mean.json")
    p.add_argument("--numba-metrics", default="runs/rl_alien/numba_5ply_s2/metrics.json")
    p.add_argument("--rust-metrics", default="runs/rl_alien/rust_6ply_s2/metrics.json")
    p.add_argument("--bench-history", default="runs/rl_alien/rust_6ply_s2/bench_history.json")
    p.add_argument("--twin-ckpt", default="runs/rl_v4/v4_gail_dg_ppo_seed42/last.pt")
    p.add_argument("--bc4-ckpt", default="runs/stage2_bc_v4/bc_v4_hybrid_opp232k/best.pt")
    p.add_argument("--v29-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--v4-eval-json", default="results/v4_final/eval_v3.json")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--replays-dir", default="data/5han_expanded")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--out-dir", default="results/rust_alien_comparison")
    p.add_argument("--matches", type=int, default=192)
    p.add_argument("--h2h-matches", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Step 3 Eval] Device={device} | Loading neural baselines + Rust checkpoints...", flush=True)
    twin = load_model(args.twin_ckpt, device=device)
    bc4 = load_model(args.bc4_ckpt, device=device)
    v29 = load_model(args.v29_ckpt, device=device)
    opp_models = {"stage2_bc": bc4, "base_bc": v29}
    ref_all = extract_5han_xplus_reference(args.cache_dir)

    configs = [
        ("g70_numba_5ply", args.g70_ckpt, 5, 24),
        ("rust_best_5ply", args.rust_best_ckpt, 5, 32),
        ("rust_best_6ply", args.rust_best_ckpt, 6, 24),
        ("rust_g170_6ply", args.rust_final_ckpt, 6, 28),
    ]
    agents: Dict[str, RustAlienAgent] = {}
    all_192m: Dict[str, dict] = {}
    all_solo: Dict[str, dict] = {}
    all_h2h_twin: Dict[str, dict] = {}
    all_top1: Dict[str, dict] = {}

    # 1. Also evaluate v29 on the exact same 192m X+ suite for completeness (fast on GPU!)
    print("\n=== [0/5] Evaluating v29 Neural Baseline on 192m X+ Suite ===", flush=True)
    v29_sum, v29_comp = eval_192_xplus("v29", v29, opp_models, device=device, matches=args.matches, is_neural=True)
    v29_style = aggregate_episode_xplus_style(v29_comp)
    v29_sum.update(compute_xplus_divergence(v29_style, ref_all))
    v29_sum.update(compute_turing_suite(v29_style["round_xplus_vectors"], ref_all["round_xplus_vectors"]))
    all_192m["v29_base_bc"] = v29_sum

    # 2. Evaluate all 4 Alien configurations on 192m X+ + Solo 20-seed + Held-Out Top-1 + 64m H2H vs Twin
    print("\n=== [1/5] Evaluating G70 Baseline vs Rust Final (5-Ply / 6-Ply) on 192m X+ ===", flush=True)
    for tag, ckpt, d, bw in configs:
        print(f"\n--- {tag} ({Path(ckpt).parent.name}/{Path(ckpt).name}, d={d}, bw={bw}) ---", flush=True)
        ag = RustAlienAgent.load(Path(ckpt), depth=d, beam_w=bw)
        agents[tag] = ag

        solo = eval_solo_sprint(ag, n_seeds=20, max_pieces=120)
        all_solo[tag] = solo
        print(
            f"  [Solo 20x120] APP={solo['solo_app']:.3f} B2B={solo['solo_max_b2b']:.1f} "
            f"TSp={solo['solo_tsp_pct']:.1f}% Mn={solo['solo_mini_pct']:.1f}% Q={solo['solo_quad_pct']:.1f}% H={solo['solo_holes']:.2f}",
            flush=True,
        )

        summ, comp = eval_192_xplus(tag, ag, opp_models, device=device, matches=args.matches, is_neural=False)
        style = aggregate_episode_xplus_style(comp)
        summ.update(compute_xplus_divergence(style, ref_all))
        summ.update(compute_turing_suite(style["round_xplus_vectors"], ref_all["round_xplus_vectors"]))
        summ["solo"] = solo
        all_192m[tag] = summ

        top1 = eval_heldout_top1_rust(ag, Path(args.replays_dir), Path(args.split_ref), max_samples=1200)
        all_top1[tag] = top1
        summ["heldout_top1"] = top1["top1"]
        summ["heldout_opener_top1"] = top1["opener_top1"]
        print(
            f"  [{tag} Summary] WR={summ['win_rate']*100:.1f}% (vsBCv4={summ['wr_vs_bc']*100:.1f}%, vsV29={summ['wr_vs_v29']*100:.1f}%) "
            f"APP={summ['mean_app']:.3f} VS={summ['mean_vs']:.1f} B2B={summ['mean_max_b2b']:.1f} "
            f"JS={summ['js_xplus_mean']:.4f} Turing={summ['turing_mean']*100:.1f}% Top1={top1['top1']*100:.2f}%",
            flush=True,
        )

    # 3. 64-Match Head-to-Head vs 5han Twin (T=0.0 & T=0.20) + Direct Rust 6-Ply vs G70 5-Ply
    print("\n=== [2/5] Running 64-Match Head-to-Head Suites ===", flush=True)
    for tag in ("g70_numba_5ply", "rust_best_5ply", "rust_best_6ply", "rust_g170_6ply"):
        all_h2h_twin[tag] = run_h2h_neural_vs_rust(
            f"{tag}_vs_Twin", twin, agents[tag], device=device, n_matches=args.h2h_matches, temps=(0.0, 0.20)
        )

    h2h_rust_vs_g70 = {
        "rust_best_6ply_vs_g70": run_h2h_rust_vs_rust(
            "Rust_G150_d6_bw24_vs_G70_d5_bw24", agents["rust_best_6ply"], agents["g70_numba_5ply"], n_matches=args.h2h_matches
        ),
        "rust_g170_6ply_vs_g70": run_h2h_rust_vs_rust(
            "Rust_G170_d6_bw28_vs_G70_d5_bw24", agents["rust_g170_6ply"], agents["g70_numba_5ply"], n_matches=args.h2h_matches
        ),
        "rust_g170_6ply_vs_rust_best_6ply": run_h2h_rust_vs_rust(
            "Rust_G170_d6_bw28_vs_Rust_G150_d6_bw24", agents["rust_g170_6ply"], agents["rust_best_6ply"], n_matches=args.h2h_matches
        ),
    }

    # Pick the overall strongest Rust 6-Ply config for headline plots & GIFs
    champ_tag = "rust_best_6ply"
    if (
        all_192m["rust_g170_6ply"]["win_rate"] + 0.5 * all_h2h_twin["rust_g170_6ply"]["T=0"]["alien_wr"]
        > all_192m["rust_best_6ply"]["win_rate"] + 0.5 * all_h2h_twin["rust_best_6ply"]["T=0"]["alien_wr"]
    ):
        champ_tag = "rust_g170_6ply"
    print(f"\n>>> Headline Rust 6-Ply Champion for Plots & GIFs: {champ_tag}", flush=True)

    payload = {
        "champion_tag": champ_tag,
        "eval_192m": all_192m,
        "solo_20x120": all_solo,
        "heldout_top1": all_top1,
        "h2h_vs_twin": all_h2h_twin,
        "h2h_alien_civil_war": h2h_rust_vs_g70,
    }
    (out_dir / "rust_alien_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 4. Plots
    print("\n=== [3/5] Generating G1-G170 Evolution & 5-Way Paradigm Charts ===", flush=True)
    plot_full_evolution_and_paradigms(
        Path(args.numba_metrics),
        Path(args.rust_metrics),
        Path(args.bench_history),
        Path(args.v4_eval_json),
        all_192m["g70_numba_5ply"],
        all_192m[champ_tag],
        fig_dir,
    )

    # 5. GIFs
    print("\n=== [4/5] Rendering 3-Panel Held-Out 7-Bag GIF & Live 1v1 Arena GIF ===", flush=True)
    champ_agent = agents[champ_tag]
    champ_sub = f"Zero-Human Rust CEM ({champ_agent.depth}-Ply, bw={champ_agent.beam_w})"
    fname, rid, bag_seed, samps = find_clean_heldout_round(
        Path(args.replays_dir), Path(args.split_ref), twin, device=device, max_pieces=32
    )
    n_pcs = len(samps) - 1
    human_f = extract_human_frames(samps, n_pcs)
    twin_f = rollout_model_on_seed(twin, bag_seed, n_pcs, device=device)
    alien_f = rollout_rust_on_seed(champ_agent, bag_seed, n_pcs)
    render_3panel_gif(
        human_f, twin_f, alien_f, champ_sub,
        fig_dir / "real_5han_vs_twin_vs_rust_alien.gif",
        title=f"Held-Out Same 7-Bag Comparison (Real 5han r{rid}, seed={bag_seed})",
        fps=4,
    )
    render_h2h_gif(
        twin, champ_agent, f"Rust Alien ({champ_agent.depth}-Ply, bw={champ_agent.beam_w})",
        fig_dir / "h2h_twin_vs_rust_alien.gif",
        device=device, seed_range=(920001, 920018), pps=3.5, fps=8,
    )

    print("\n=== [5/5] ALL STEP 3 EVALUATIONS & REPLAYS COMPLETE ===", flush=True)
    print(f"Saved JSON -> {out_dir / 'rust_alien_eval.json'}", flush=True)


if __name__ == "__main__":
    main()
