"""Inference Softmax Temperature Ablation (T in {0.0 (Greedy), 0.5, 0.7, 0.85, 1.0}).

Directly validates the proposal's Softmax Temperature Sampling hypothesis (human variability
vs tactical sharpness/APP) across Stage 2 BC, Pure PPO, KL-PPO (beta=0.08), and KL-GRPO (beta=0.08).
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
import torch

from inference import load_model
from rl_env.vec_env import AsyncVec1v1Env
from rl_eval.evaluate_suite import build_test_match_specs, ci95_t, eval_online_suite
from rl_eval.style_metrics import (
    aggregate_episode_style,
    compute_style_divergence,
    compute_turing_accuracy,
    extract_5han_reference_style,
)


def plot_temperature_ablation(grouped: dict, temps: List[float], ref_app: float, fig_path: Path):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    models = [
        ("stage2_bc", "Stage 2 BC (pi_BC)", "#1f77b4", "D"),
        ("ppo_beta0", "Pure PPO (beta=0)", "#d62728", "o"),
        ("ppo_beta0.08", "KL-PPO (beta=0.08)", "#2ca02c", "o"),
        ("grpo_beta0.08", "KL-GRPO (beta=0.08)", "#9467bd", "P"),
    ]
    xs = np.array(temps, dtype=np.float64)

    for gkey, lbl, col, mk in models:
        if gkey not in grouped:
            continue
        wr_m = [grouped[gkey][f"{t:g}"]["win_rate"]["mean"] * 100 for t in temps]
        wr_c = [grouped[gkey][f"{t:g}"]["win_rate"]["ci95"] * 100 for t in temps]
        app_m = [grouped[gkey][f"{t:g}"]["mean_app"]["mean"] for t in temps]
        app_c = [grouped[gkey][f"{t:g}"]["mean_app"]["ci95"] for t in temps]
        js_m = [grouped[gkey][f"{t:g}"]["js_core_mean"]["mean"] for t in temps]
        js_c = [grouped[gkey][f"{t:g}"]["js_core_mean"]["ci95"] for t in temps]

        axes[0].errorbar(xs, wr_m, yerr=wr_c, fmt=f"-{mk}", color=col, capsize=4, linewidth=2, label=lbl)
        axes[1].errorbar(xs, app_m, yerr=app_c, fmt=f"-{mk}", color=col, capsize=4, linewidth=2, label=lbl)
        axes[2].errorbar(xs, js_m, yerr=js_c, fmt=f"-{mk}", color=col, capsize=4, linewidth=2, label=lbl)

    axes[0].set_title("1v1 Win Rate vs. Inference Temperature")
    axes[0].set_xlabel("Sampling Temperature T (0 = Greedy)")
    axes[0].set_ylabel("Win Rate (%)")
    axes[0].legend(fontsize=8)

    axes[1].axhline(ref_app, color="#222222", linestyle="--", linewidth=1.4, label=f"Real 5han ({ref_app:.3f})")
    axes[1].set_title("Official RAW APP vs. Inference Temperature")
    axes[1].set_xlabel("Sampling Temperature T (0 = Greedy)")
    axes[1].set_ylabel("RAW Attack Per Piece (APP)")
    axes[1].legend(fontsize=8)

    axes[2].set_title("Style JS Divergence vs. Inference Temperature")
    axes[2].set_xlabel("Sampling Temperature T (0 = Greedy)")
    axes[2].set_ylabel("Online Style JS_core (Lower = More Faithful)")

    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(["Greedy\n(0.0)" if t == 0 else f"{t:g}" for t in temps])

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rl-root", default="runs/rl")
    p.add_argument("--bc-ckpt", default="runs/stage2_bc/best.pt")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.5, 0.7, 0.85, 1.0])
    p.add_argument("--matches", type=int, default=144)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--opp-temp", type=float, default=0.70)
    p.add_argument("--ckpt-name", default="last.pt", choices=["last.pt", "best.pt"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    rl_root = Path(args.rl_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_all = extract_5han_reference_style("data/cache")
    ref_bc = load_model(args.bc_ckpt, device=device)
    base_v29 = load_model("runs/5han/v29/archive_pretrain_seed42/best.pt", device=device)
    opp_models = {"stage2_bc": ref_bc, "base_bc": base_v29}

    targets: List[Tuple[str, str, Path]] = [
        ("stage2_bc", "seed42", Path(args.bc_ckpt)),
    ]
    for cond in ("ppo_beta0", "ppo_beta0.08", "grpo_beta0.08"):
        for s in (42, 100, 2026):
            cp = rl_root / f"{cond}_seed{s}" / args.ckpt_name
            if cp.exists():
                targets.append((cond, f"seed{s}", cp))

    match_specs = build_test_match_specs(args.matches, base_seed=600000)
    vec = AsyncVec1v1Env(
        num_envs=args.num_envs,
        num_workers=args.num_workers,
        env_kwargs={"max_pieces": 260, "agent_pps": 3.5},
    )

    per_run = []
    try:
        for gkey, slabel, cp in targets:
            model = load_model(str(cp), device=device)
            for temp in args.temps:
                t0 = time.perf_counter()
                on_m, episodes = eval_online_suite(
                    model, opp_models, vec, device, match_specs,
                    agent_temp=temp, opp_temp=args.opp_temp,
                )
                ai_style = aggregate_episode_style(episodes)
                js_m = compute_style_divergence(ai_style, ref_all)
                turing = compute_turing_accuracy(ai_style["round_vectors"], ref_all["round_vectors"])
                rec = {
                    "group": gkey,
                    "seed": slabel,
                    "temp": temp,
                    **on_m,
                    **js_m,
                    "turing_acc": turing,
                    "hold_rate": ai_style["hold_rate"],
                    "eval_sec": round(time.perf_counter() - t0, 1),
                }
                per_run.append(rec)
                print(
                    f"[Temp={temp:4.2f}] {gkey:14s} {slabel:8s} ({rec['eval_sec']:4.1f}s) | "
                    f"WR={rec['win_rate']*100:5.1f}% | RAW APM={rec['mean_apm']:5.1f} APP={rec['mean_app']:.3f} "
                    f"(netAPP={rec['mean_net_app']:.3f}) | JS_core={rec['js_core_mean']:.4f} Turing={rec['turing_acc']*100:5.1f}%",
                    flush=True,
                )
    finally:
        vec.close()

    # Group by (model, temp)
    grouped: Dict[str, Dict[str, dict]] = {}
    mkeys = ["win_rate", "mean_apm", "mean_app", "mean_net_app", "js_core_mean", "js_well", "js_clear", "turing_acc"]
    for gkey in dict.fromkeys(r["group"] for r in per_run):
        grouped[gkey] = {}
        for temp in args.temps:
            runs = [r for r in per_run if r["group"] == gkey and r["temp"] == temp]
            entry = {"n_seeds": len(runs)}
            for mk in mkeys:
                vals = [r[mk] for r in runs if not math.isnan(r[mk])]
                mean, std, ci = ci95_t(vals)
                if len(runs) == 1 and mk == "win_rate":
                    ci = runs[0]["win_rate_ci95"]
                entry[mk] = {"mean": mean, "std": std, "ci95": ci}
            grouped[gkey][f"{temp:g}"] = entry

    out_payload = {
        "config": vars(args),
        "ref_5han_raw_app": ref_all["mean_app"],
        "per_run": per_run,
        "grouped": grouped,
    }
    (out_dir / "temperature_ablation.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Markdown table
    lines = [
        "# Inference Softmax Temperature Ablation (3.5 PPS, Official RAW APP/APM)",
        "",
        f"Real 5han reference RAW APP = `{ref_all['mean_app']:.3f}` (at 3.5 PPS = `{ref_all['mean_app']*210:.1f}` APM, at 3.68 PPS = `{ref_all['mean_app']*3.68*60:.1f}` APM).",
        "",
        "| Model | Temp | Win Rate (%) | RAW APM (@3.5 PPS) | RAW APP | Net APP | JS_core (↓) | Turing Acc (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, by_t in grouped.items():
        for temp in args.temps:
            e = by_t[f"{temp:g}"]
            lines.append(
                f"| `{gkey}` | `{temp:g}` | {e['win_rate']['mean']*100:.1f} ± {e['win_rate']['ci95']*100:.1f} | "
                f"{e['mean_apm']['mean']:.1f} | **{e['mean_app']['mean']:.3f}** | {e['mean_net_app']['mean']:.3f} | "
                f"{e['js_core_mean']['mean']:.4f} | {e['turing_acc']['mean']*100:.1f} |"
            )
    (out_dir / "temperature_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_temperature_ablation(grouped, args.temps, ref_all["mean_app"], out_dir / "figures" / "temperature_ablation.png")
    print(f"[Temp Eval] Saved table, JSON, and figure to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
