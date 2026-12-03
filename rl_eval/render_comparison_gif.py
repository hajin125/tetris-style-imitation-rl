"""Render side-by-side TETR.IO Season 2 1v1 comparison GIFs with live Danger-Gate telemetry.

Records deterministic same-seed 1v1 matches for up to 4 models (e.g., Stage 2 BC, Pure PPO,
Uniform KL-PPO, Danger-Gated KL-PPO) against an identical opponent, and renders a crisp
synchronized animated GIF showing:
  - Agent 10x22 board (stack vs garbage blocks) + red incoming-garbage bar
  - Mini Opponent 10x20 board thumbnail
  - Live RAW APP / APM, B2B, Holes, and Danger-Gated d(s_t) & beta(s_t) gauge bar
"""
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from v4_features import collate_v4_batch
from inference import load_model
from rl_algo.danger_gate import compute_state_beta
from rl_env.tetrio_1v1 import Tetrio1v1Env


def _load_font(size: int) -> ImageFont.ImageFont:
    for fname in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(fname, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _snapshot_board(board, visible_rows: int = 22) -> np.ndarray:
    """Return [visible_rows, 10] uint8 array: 0=empty, 1=normal block, 2=garbage block."""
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


@torch.inference_mode()
def record_1v1_match(
    model,
    opp_model,
    *,
    match_seed: int,
    opp_kind: str = "stage2_bc",
    agent_temp: float = 0.5,
    opp_temp: float = 0.7,
    agent_pps: float = 3.5,
    opp_pps: float = 3.5,
    max_pieces: int = 200,
    beta_safe: float = 0.45,
    beta_danger: float = 0.015,
    gate_mode: str = "sigmoid",
    h0: float = 10.0,
    g0: float = 4.0,
    k0: float = 10.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[List[dict], dict]:
    """Run one deterministic 1v1 match and record frame snapshots after every agent placement."""
    model.eval()
    if opp_model is not None:
        opp_model.eval()

    rng_act = torch.Generator(device="cpu").manual_seed(match_seed * 31 + 7)
    rng_opp = torch.Generator(device="cpu").manual_seed(match_seed * 31 + 13)

    env = Tetrio1v1Env(max_pieces=max_pieces, agent_pps=agent_pps)
    obs, turn, info = env.reset(seed=match_seed, opp_kind=opp_kind, agent_pps=agent_pps, opp_pps=opp_pps)

    frames: List[dict] = []
    info: dict = {}
    done = False

    def _pick(m, ob, temp, gen):
        batch = {k: v.to(device) for k, v in collate_v4_batch([ob]).items()}
        logits = m(**batch)["logits"][0]
        if temp <= 0:
            a = int(logits.argmax().item())
        else:
            probs = torch.softmax(logits / temp, dim=-1).cpu()
            a = int(torch.multinomial(probs, 1, generator=gen).item())
        return a, batch

    while not done:
        if turn == 0:
            act, batch = _pick(model, obs, agent_temp, rng_act)
            # Compute live Danger Gate score & beta on this exact pre-decision state
            b_vec, d_stats = compute_state_beta(
                batch["board"], batch["incoming_garbage"],
                beta_safe=beta_safe, beta_danger=beta_danger, mode=gate_mode,
                h0=h0, g0=g0, k0=k0,
            )
            danger_val = float(d_stats["danger"][0].item())
            beta_val = float(b_vec[0].item())
            mh_val = float(d_stats["max_height"][0].item())
            holes_val = float(d_stats["holes"][0].item())
            inc_val = int(env.p0.pending_amount())

            obs, _, done, turn, info = env.step_turn(act)

            t0 = env.p0.telemetry
            t_sec = max(0.01, env.p0.next_time)
            raw_atk = t0.attack_sent + t0.garbage_canceled
            frames.append({
                "t_sec": t_sec,
                "agent_board": _snapshot_board(env.p0.board, 22),
                "opp_board": _snapshot_board(env.p1.board, 20),
                "agent_inc": int(env.p0.pending_amount()),
                "opp_inc": int(env.p1.pending_amount()),
                "pieces": t0.pieces,
                "raw_app": raw_atk / max(1, t0.pieces),
                "raw_apm": raw_atk / (t_sec / 60.0),
                "b2b": env.p0.b2b,
                "combo": max(0, env.p0.combo),
                "holes": holes_val,
                "max_h": mh_val,
                "danger": danger_val,
                "beta": beta_val,
                "pre_inc": inc_val,
                "done": done,
                "winner": env.winner if done else None,
            })
        else:
            act, _ = _pick(opp_model, obs, opp_temp, rng_opp)
            obs, _, done, turn, info = env.step_turn(act)
            if done and frames:
                frames[-1]["done"] = True
                frames[-1]["winner"] = env.winner
                frames[-1]["agent_board"] = _snapshot_board(env.p0.board, 22)
                frames[-1]["opp_board"] = _snapshot_board(env.p1.board, 20)

    return frames, info


def _danger_color(d: float) -> Tuple[int, int, int]:
    """Interpolate green (safe) -> amber (mid) -> crimson (danger)."""
    d = max(0.0, min(1.0, d))
    if d < 0.5:
        u = d * 2.0
        return (int(46 + u * (245 - 46)), int(204 + u * (158 - 204)), int(113 + u * (11 - 113)))
    u = (d - 0.5) * 2.0
    return (int(245 + u * (239 - 245)), int(158 + u * (68 - 158)), int(11 + u * (68 - 11)))


def _draw_board(
    draw: ImageDraw.ImageDraw,
    grid: np.ndarray,
    x0: int,
    y0: int,
    cell: int,
    inc_lines: int,
    accent: Tuple[int, int, int],
    border_col: Tuple[int, int, int],
):
    rows, cols = grid.shape
    w, h = cols * cell, rows * cell
    # Garbage meter on left (5px wide)
    gx0 = x0 - 8
    draw.rectangle([gx0, y0, gx0 + 5, y0 + h], fill=(35, 39, 48))
    if inc_lines > 0:
        gh = min(h, inc_lines * cell)
        draw.rectangle([gx0, y0 + h - gh, gx0 + 5, y0 + h], fill=(239, 68, 68))

    # Board background & faint grid
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(18, 22, 30), outline=border_col, width=2)
    for r in range(rows):
        ry = y0 + (rows - 1 - r) * cell
        for c in range(cols):
            cx = x0 + c * cell
            v = grid[r, c]
            if v == 1:
                draw.rectangle([cx + 1, ry + 1, cx + cell - 2, ry + cell - 2], fill=accent)
            elif v == 2:
                draw.rectangle([cx + 1, ry + 1, cx + cell - 2, ry + cell - 2], fill=(115, 125, 138))
            else:
                draw.rectangle([cx, ry, cx + cell, ry + cell], outline=(28, 33, 44))


def render_grid_gif(
    panels: List[dict],
    out_path: Path,
    *,
    fps: int = 8,
    step_dt: float = 0.285,
    title: str = "TETR.IO Season 2 1v1 — Same-Seed Policy Comparison (3.5 PPS)",
):
    """Render synchronized multi-panel comparison GIF."""
    n = len(panels)
    cell = 15
    mini_cell = 6
    panel_w = 278
    panel_h = 492
    pad = 14
    header_h = 36
    W = pad + n * (panel_w + pad)
    H = header_h + panel_h + pad

    f_title = _load_font(15)
    f_name = _load_font(13)
    f_stat = _load_font(11)
    f_badge = _load_font(18)

    max_t = max(p["frames"][-1]["t_sec"] for p in panels if p["frames"])
    # Sync timestamps + hold final frame for 1.5s
    times = list(np.arange(0.0, max_t + step_dt, step_dt))
    times.extend([max_t] * max(1, int(fps * 1.5)))

    gif_frames: List[Image.Image] = []
    for t in times:
        img = Image.new("RGB", (W, H), (11, 14, 20))
        draw = ImageDraw.Draw(img)
        draw.text((pad, 9), f"{title}   |   t = {t:5.1f}s", fill=(235, 240, 248), font=f_title)

        for idx, p in enumerate(panels):
            px = pad + idx * (panel_w + pad)
            py = header_h
            # Find latest frame <= t
            frs = p["frames"]
            fr = frs[0]
            for cand in frs:
                if cand["t_sec"] <= t + 1e-6:
                    fr = cand
                else:
                    break

            d_val = fr["danger"]
            d_col = _danger_color(d_val)
            card_border = d_col if (p.get("is_dg") and d_val >= 0.5) else (50, 58, 72)
            draw.rounded_rectangle([px, py, px + panel_w, py + panel_h], radius=8, fill=(22, 27, 36), outline=card_border, width=2)

            # Panel title
            draw.text((px + 10, py + 8), p["label"], fill=p["color"], font=f_name)
            draw.text((px + 10, py + 26), p.get("subtitle", ""), fill=(165, 175, 190), font=f_stat)

            # Main Agent board (10x22 -> 150x330)
            bx = px + 18
            by = py + 46
            _draw_board(draw, fr["agent_board"], bx, by, cell, fr["agent_inc"], p["color"], card_border)

            # Mini Opponent board on the right (10x20 -> 60x120)
            ox = bx + 10 * cell + 24
            oy = by + 16
            draw.text((ox - 6, by), "OPP", fill=(160, 170, 185), font=f_stat)
            _draw_board(draw, fr["opp_board"], ox, oy, mini_cell, fr["opp_inc"], (180, 110, 190), (65, 72, 88))

            # Right-column live stats
            sy = oy + 20 * mini_cell + 14
            sx = ox - 10
            stat_lines = [
                f"Pcs: {fr['pieces']:3d}",
                f"APP: {fr['raw_app']:.2f}",
                f"APM: {fr['raw_apm']:4.0f}",
                f"B2B: {fr['b2b']:2d}",
                f"Hol: {fr['holes']:2.0f}",
                f"Hgt: {fr['max_h']:2.0f}",
            ]
            for li, line in enumerate(stat_lines):
                draw.text((sx, sy + li * 16), line, fill=(215, 222, 234), font=f_stat)

            # Danger gauge & beta readout at bottom
            gy = by + 22 * cell + 12
            gx = px + 12
            gw = panel_w - 24
            beta_str = (
                f"beta(s)={fr['beta']:.3f}" if p.get("is_dg")
                else f"beta={p.get('fixed_beta', 0.0):.2f} (fixed)"
            )
            draw.text((gx, gy), f"Danger d(s)={d_val:.2f} | {beta_str}", fill=(225, 232, 242), font=f_stat)
            bar_y = gy + 18
            draw.rectangle([gx, bar_y, gx + gw, bar_y + 12], fill=(36, 42, 54), outline=(70, 78, 94))
            fill_w = int(gw * max(0.0, min(1.0, d_val)))
            if fill_w > 0:
                draw.rectangle([gx + 1, bar_y + 1, gx + fill_w - 1, bar_y + 11], fill=d_col)
            # 0.5 threshold tick
            draw.line([gx + gw // 2, bar_y - 2, gx + gw // 2, bar_y + 14], fill=(240, 240, 240), width=1)

            # Outcome banner when match finishes
            if fr["done"] and t >= fr["t_sec"] - 1e-6:
                if fr["winner"] == 0:
                    badge, bcol = "WIN", (34, 197, 94)
                elif fr["winner"] == 1:
                    badge, bcol = "KO", (239, 68, 68)
                else:
                    badge, bcol = "DRAW", (234, 179, 8)
                bw, bh = 86, 32
                cx = bx + (10 * cell - bw) // 2
                cy = by + (22 * cell - bh) // 2
                draw.rounded_rectangle([cx, cy, cx + bw, cy + bh], radius=6, fill=(15, 18, 26), outline=bcol, width=3)
                draw.text((cx + 22, cy + 5), badge, fill=bcol, font=f_badge)

        gif_frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"[GIF] Saved {len(gif_frames)} frames ({W}x{H}) -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bc-ckpt", default="runs/stage2_bc_v3/best.pt")
    p.add_argument("--bc-label", default="Stage 2 BC v3")
    p.add_argument("--ppo0-ckpt", default="runs/rl_v3/v3_ppo_beta0_seed42/last.pt")
    p.add_argument("--ppo008-ckpt", default="runs/rl_v3/v3_ppo_uniform0.08_seed42/last.pt")
    p.add_argument("--dg-ckpt", required=True, help="Danger-Gated KL-PPO checkpoint path")
    p.add_argument("--dg-label", default="Danger-Gated KL-PPO")
    p.add_argument("--beta-safe", type=float, default=0.45)
    p.add_argument("--beta-danger", type=float, default=0.015)
    p.add_argument("--gate-mode", default="sigmoid")
    p.add_argument("--opp-kind", default="stage2_bc", choices=["stage2_bc", "base_bc"])
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--seed", type=int, default=800001)
    p.add_argument("--agent-temp", type=float, default=0.0)
    p.add_argument("--opp-temp", type=float, default=0.20)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--output", default="results/v3_final/figures/comparison_1v1_v3.gif")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    opp_ckpt = args.bc_ckpt if args.opp_kind == "stage2_bc" else args.base_ckpt
    opp_model = load_model(opp_ckpt, device=device)

    specs = [
        (args.bc_label, "v4 Adapter BC (No RL)", args.bc_ckpt, (56, 189, 248), False, 0.0),
        ("Pure PPO (b=0)", "No KL (Style Drift)", args.ppo0_ckpt, (248, 113, 113), False, 0.0),
        ("Uniform KL-PPO", "Fixed beta=0.08", args.ppo008_ckpt, (74, 222, 128), False, 0.08),
        (args.dg_label, f"{args.gate_mode} {args.beta_safe:g}->{args.beta_danger:g}", args.dg_ckpt, (251, 146, 60), True, 0.0),
    ]

    panels = []
    for label, subtitle, ckpt, color, is_dg, fixed_b in specs:
        m = load_model(ckpt, device=device)
        frames, info = record_1v1_match(
            m, opp_model,
            match_seed=args.seed,
            opp_kind=args.opp_kind,
            agent_temp=args.agent_temp,
            opp_temp=args.opp_temp,
            beta_safe=args.beta_safe,
            beta_danger=args.beta_danger,
            gate_mode=args.gate_mode,
            device=device,
        )
        res = "WIN" if info.get("winner") == 0 else ("KO" if info.get("winner") == 1 else "DRAW")
        print(
            f"  Recorded {label:20s}: {res:4s} | pcs={frames[-1]['pieces']:3d} "
            f"| RAW APP={frames[-1]['raw_app']:.3f} ({frames[-1]['raw_apm']:.1f} APM)",
            flush=True,
        )
        panels.append({
            "label": label,
            "subtitle": subtitle,
            "color": color,
            "is_dg": is_dg,
            "fixed_beta": fixed_b,
            "frames": frames,
        })

    render_grid_gif(
        panels,
        Path(args.output),
        fps=args.fps,
        title=f"TETR.IO Season 2 1v1 (Seed {args.seed}, T={args.agent_temp:g} vs {args.opp_kind})",
    )


if __name__ == "__main__":
    main()
