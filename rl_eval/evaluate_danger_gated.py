"""Evaluation and Safe-vs-Crisis KL Diagnostic Suite for Danger-Gated KL-PPO / KL-GRPO.

Compares Danger-Gated RL models against Stage 2 BC, Pure PPO, Uniform KL-PPO (beta=0.08, 0.25),
and Uniform KL-GRPO across:
  1. Offline Held-Out 5han Test Set decomposed into Safe (d < 0.3) vs Crisis (d >= 0.5) states:
     Test Top-1, NLL, KL_safe, KL_danger, and Selectivity Ratio (KL_danger / KL_safe).
  2. Online 1v1 Evaluation (192 fixed matches) across T in {0.0, 0.5, 1.0}:
     Win Rate, Official RAW APM/APP, JS_core, JS_well, and Style Turing Accuracy.
  3. Publication figures: Safe-vs-Crisis KL Selectivity & Style-Performance Pareto Frontier.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import CachedReplayDataset, collate_tetris_batch
from inference import load_model
from rl_algo.actor_critic import exact_categorical_kl
from rl_algo.danger_gate import compute_danger_score
from rl_env.vec_env import AsyncVec1v1Env
from rl_eval.evaluate_suite import build_test_match_specs, ci95_t, eval_online_suite
from rl_eval.style_metrics import (
    aggregate_episode_style,
    compute_style_divergence,
    compute_turing_accuracy,
    extract_5han_reference_style,
)
from split_protocol import read_split_reference, split_with_reference


def load_test_loader(data_dir: str, split_ref: str, cache_dir: str = "data/cache", batch_size: int = 128):
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    ds = CachedReplayDataset(paths, cache_dir=cache_dir, username="5han")
    ds.sources = [{"file": str(p), "sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest()} for p in paths]
    ref = read_split_reference(split_ref)
    indices, _ = split_with_reference(ds, ref, "5han")
    test_ds = Subset(ds, indices["test"])
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_tetris_batch, num_workers=0)


@torch.inference_mode()
def evaluate_offline_safe_danger(
    model,
    ref_model,
    test_loader,
    device: torch.device,
    h0: float = 14.0,
    g0: float = 4.0,
    k0: float = 10.0,
) -> dict:
    """Evaluate held-out 5han Test fidelity decomposed into Safe (d<0.3) vs Crisis (d>=0.5) states."""
    model.eval()
    ref_model.eval()
    total = top1 = top3 = 0
    nll_sum = kl_sum = 0.0
    safe_n = danger_n = 0
    safe_kl = danger_kl = 0.0
    safe_top1 = danger_top1 = 0
    safe_nll = danger_nll = 0.0

    for batch in test_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        logits = model(**batch)["logits"]
        ref_logits = ref_model(**batch)["logits"]
        mask = batch["cand_mask"]

        log_p = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
        nll_vec = F.nll_loss(log_p, target, reduction="none")
        kl_vec = exact_categorical_kl(logits, ref_logits, mask)
        c1 = logits.argmax(dim=-1) == target
        k3 = min(3, logits.shape[-1])
        c3 = (logits.topk(k3, dim=-1).indices == target[:, None]).any(dim=-1)

        total += target.numel()
        top1 += int(c1.sum().item())
        top3 += int(c3.sum().item())
        nll_sum += float(nll_vec.sum().item())
        kl_sum += float(kl_vec.sum().item())

        danger_vec, _ = compute_danger_score(
            batch["board"], batch["incoming_garbage"], mode="sigmoid", h0=h0, g0=g0, k0=k0,
        )
        sm = danger_vec < 0.3
        dm = danger_vec >= 0.5
        if sm.any():
            safe_n += int(sm.sum().item())
            safe_kl += float(kl_vec[sm].sum().item())
            safe_top1 += int(c1[sm].sum().item())
            safe_nll += float(nll_vec[sm].sum().item())
        if dm.any():
            danger_n += int(dm.sum().item())
            danger_kl += float(kl_vec[dm].sum().item())
            danger_top1 += int(c1[dm].sum().item())
            danger_nll += float(nll_vec[dm].sum().item())

    kl_s = safe_kl / max(1, safe_n)
    kl_d = danger_kl / max(1, danger_n)
    return {
        "test_samples": total,
        "safe_samples": safe_n,
        "danger_samples": danger_n,
        "test_top1": top1 / max(1, total),
        "test_top3": top3 / max(1, total),
        "test_nll": nll_sum / max(1, total),
        "test_kl_bc": kl_sum / max(1, total),
        "test_kl_safe": kl_s,
        "test_kl_danger": kl_d,
        "test_kl_selectivity": kl_d / max(1e-6, kl_s) if kl_s > 1e-6 else 0.0,
        "test_top1_safe": safe_top1 / max(1, safe_n),
        "test_top1_danger": danger_top1 / max(1, danger_n),
        "test_nll_safe": safe_nll / max(1, safe_n),
        "test_nll_danger": danger_nll / max(1, danger_n),
    }


def _short_label(gkey: str) -> str:
    mapping = {
        "stage2_bc": "Stage 2 BC",
        "ppo_beta0": "Pure PPO\n(b=0)",
        "ppo_beta0.08": "Uniform\nKL-PPO (0.08)",
        "ppo_beta0.25": "Uniform\nKL-PPO (0.25)",
        "grpo_beta0.08": "Uniform\nKL-GRPO (0.08)",
        "dg_ppo_sigmoid_s0.25_d0.005": "DG-PPO\nSig (0.25/0.005)",
        "dg_ppo_sigmoid_s0.5_d0.01": "DG-PPO\nSig (0.5/0.01)",
        "dg_ppo_sigmoid_s1_d0.01": "DG-PPO\nSig (1.0/0.01)",
        "dg_ppo_hard_s0.5_d0.01": "DG-PPO\nHard (0.5/0.01)",
        "dg_grpo_sigmoid_s0.5_d0.01": "DG-GRPO\nSig (0.5/0.01)",
    }
    return mapping.get(gkey, gkey.replace("_", "\n"))


def plot_safe_vs_danger_and_pareto(grouped_offline: dict, grouped_online: dict, fig_path: Path):
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.4))

    # Panel 1: Safe-State KL vs Crisis-State KL across RL models
    rl_keys = [k for k in grouped_offline.keys() if k != "stage2_bc"]
    x = np.arange(len(rl_keys))
    w = 0.36
    safe_means = [grouped_offline[k]["test_kl_safe"]["mean"] for k in rl_keys]
    safe_cis = [grouped_offline[k]["test_kl_safe"]["ci95"] for k in rl_keys]
    dng_means = [grouped_offline[k]["test_kl_danger"]["mean"] for k in rl_keys]
    dng_cis = [grouped_offline[k]["test_kl_danger"]["ci95"] for k in rl_keys]

    axes[0].bar(x - w / 2, safe_means, w, yerr=safe_cis, capsize=3, color="#1f77b4", label="Safe States (d < 0.3)")
    axes[0].bar(x + w / 2, dng_means, w, yerr=dng_cis, capsize=3, color="#d62728", label="Crisis States (d >= 0.5)")
    for i, k in enumerate(rl_keys):
        ratio = grouped_offline[k]["test_kl_selectivity"]["mean"]
        top_y = max(safe_means[i] + safe_cis[i], dng_means[i] + dng_cis[i])
        axes[0].text(x[i], top_y + 0.008, f"{ratio:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([_short_label(k).replace("\n", " ") for k in rl_keys], fontsize=8, rotation=24, ha="right")
    axes[0].set_ylabel("Held-Out 5han KL(pi || pi_BC)")
    axes[0].set_title("State-Conditional Policy Drift\n(Selectivity = KL_danger / KL_safe)")
    axes[0].legend(fontsize=8.2)

    palette = {
        "stage2_bc": ("#1f77b4", "D"),
        "ppo_beta0": ("#d62728", "o"),
        "ppo_beta0.08": ("#2ca02c", "o"),
        "ppo_beta0.25": ("#17becf", "o"),
        "grpo_beta0.08": ("#9467bd", "P"),
        "dg_ppo_sigmoid_s0.25_d0.005": ("#d62798", "*"),
        "dg_ppo_sigmoid_s0.5_d0.01": ("#ff7f0e", "*"),
        "dg_ppo_sigmoid_s1_d0.01": ("#e377c2", "*"),
        "dg_ppo_hard_s0.5_d0.01": ("#8c564b", "s"),
        "dg_grpo_sigmoid_s0.5_d0.01": ("#bcbd22", "X"),
    }

    # Panel 2: Pareto Frontier at T=0.5 (Win Rate vs Online Style JS_core)
    # Panel 3: Pareto Frontier at T=0.0 (Greedy Win Rate vs Held-Out 5han Test Top-1)
    for ax_idx, (t_key, x_mode, title_str) in enumerate(
        [
            ("0.5", "js", "Stochastic Play Pareto Frontier (T=0.5)"),
            ("0", "top1", "Peak Strength vs. 5han Fidelity (T=0.0 Greedy)"),
        ],
        start=1,
    ):
        ax = axes[ax_idx]
        for gkey, by_t in grouped_online.items():
            if t_key not in by_t:
                continue
            e = by_t[t_key]
            col, mk = palette.get(gkey, ("#333333", "^"))
            ms = 13 if mk == "*" else 8
            if x_mode == "js":
                xv, xe = e["js_core_mean"]["mean"], e["js_core_mean"]["ci95"]
            else:
                off_e = grouped_offline[gkey]
                xv, xe = off_e["test_top1"]["mean"] * 100.0, off_e["test_top1"]["ci95"] * 100.0
            ax.errorbar(
                xv,
                e["win_rate"]["mean"] * 100.0,
                xerr=xe,
                yerr=e["win_rate"]["ci95"] * 100.0,
                fmt=mk,
                color=col,
                markersize=ms,
                capsize=4,
                label=_short_label(gkey).replace("\n", " "),
            )
        if x_mode == "js":
            ax.invert_xaxis()
            ax.set_xlabel("Online Style JS_core vs. Real 5han (Right = More Faithful)")
        else:
            ax.set_xlabel("Held-Out 5han Test Top-1 Accuracy (%) (Right = More Faithful)")
        ax.set_ylabel(f"1v1 Win Rate (%) at T={t_key}")
        ax.set_title(title_str)
        ax.legend(fontsize=7.6, loc="lower left")

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def discover_targets(
    bc_ckpt: Path,
    uniform_root: Path,
    dg_root: Path,
    seeds: List[int],
    ckpt_name: str,
    dg_groups: List[str] = None,
) -> List[Tuple[str, str, Path]]:
    targets: List[Tuple[str, str, Path]] = [("stage2_bc", "seed42", bc_ckpt)]
    for cond in ("ppo_beta0", "ppo_beta0.08", "ppo_beta0.25", "grpo_beta0.08"):
        for s in seeds:
            cp = uniform_root / f"{cond}_seed{s}" / ckpt_name
            if cp.exists():
                targets.append((cond, f"seed{s}", cp))

    if dg_root.exists():
        dg_dirs = sorted([d for d in dg_root.iterdir() if d.is_dir()])
        for d in dg_dirs:
            m = re.match(r"^(.+)_seed(\d+)$", d.name)
            if not m:
                continue
            gkey, s_num = m.group(1), int(m.group(2))
            if s_num not in seeds:
                continue
            if dg_groups is not None and gkey not in dg_groups:
                continue
            cp = d / ckpt_name
            if cp.exists():
                targets.append((gkey, f"seed{s_num}", cp))
    return targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dg-root", default="runs/rl_dg")
    p.add_argument("--uniform-root", default="runs/rl_expanded")
    p.add_argument("--bc-ckpt", default="runs/stage2_bc_expanded/best.pt")
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--output-dir", default="results_dg")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--matches", type=int, default=192)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--opp-temp", type=float, default=0.70)
    p.add_argument("--ckpt-name", default="last.pt", choices=["last.pt", "best.pt"])
    p.add_argument("--dg-groups", nargs="+", default=None, help="Optional subset of DG group prefixes to evaluate")
    p.add_argument("--resume", action="store_true", help="Reuse existing entries in eval_danger_gated.json")
    p.add_argument("--seed-cache-from", default=None, help="Optional earlier eval_danger_gated.json to seed cache from")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_all = extract_5han_reference_style("data/cache")
    test_loader = load_test_loader(args.data_dir, args.split_ref)
    ref_bc = load_model(args.bc_ckpt, device=device)
    base_v29 = load_model(args.base_ckpt, device=device)
    opp_models = {"stage2_bc": ref_bc, "base_bc": base_v29}

    targets = discover_targets(
        Path(args.bc_ckpt), Path(args.uniform_root), Path(args.dg_root), args.seeds, args.ckpt_name,
        dg_groups=args.dg_groups,
    )
    print(f"[DG Eval] Discovered {len(targets)} checkpoints across seeds={args.seeds}, temps={args.temps}", flush=True)

    cached_off: Dict[Tuple[str, str], dict] = {}
    cached_on: Dict[Tuple[str, str, float], dict] = {}
    cache_sources = []
    if args.seed_cache_from and Path(args.seed_cache_from).exists():
        cache_sources.append(Path(args.seed_cache_from))
    json_path = out_dir / "eval_danger_gated.json"
    if args.resume and json_path.exists():
        cache_sources.append(json_path)
    for src in cache_sources:
        prev = json.loads(src.read_text(encoding="utf-8"))
        for r in prev.get("per_run_offline", []):
            cached_off[(r["group"], r["seed"])] = r
        for r in prev.get("per_run_online", []):
            cached_on[(r["group"], r["seed"], float(r["temp"]))] = r
    if cached_off or cached_on:
        print(f"[DG Eval] Loaded {len(cached_off)} offline & {len(cached_on)} online cached entries", flush=True)

    match_specs = build_test_match_specs(args.matches, base_seed=700000)
    vec = AsyncVec1v1Env(
        num_envs=args.num_envs,
        num_workers=args.num_workers,
        env_kwargs={"max_pieces": 260, "agent_pps": 3.5},
    )

    per_run_offline = []
    per_run_online = []
    try:
        for gkey, slabel, cp in targets:
            need_off = (gkey, slabel) not in cached_off
            need_temps = [t for t in args.temps if (gkey, slabel, float(t)) not in cached_on]
            model = load_model(str(cp), device=device) if (need_off or need_temps) else None

            if need_off:
                off_m = evaluate_offline_safe_danger(model, ref_bc, test_loader, device)
                rec_off = {"group": gkey, "seed": slabel, "ckpt": str(cp), **off_m}
                print(
                    f"[Offline] {gkey:28s} {slabel:8s} | Top1={off_m['test_top1']*100:5.2f}% "
                    f"(safe={off_m['test_top1_safe']*100:5.2f}% dng={off_m['test_top1_danger']*100:5.2f}%) "
                    f"| NLL={off_m['test_nll']:.4f} | KL safe={off_m['test_kl_safe']:.4f} "
                    f"dng={off_m['test_kl_danger']:.4f} ({off_m['test_kl_selectivity']:.2f}x)",
                    flush=True,
                )
            else:
                rec_off = cached_off[(gkey, slabel)]
            per_run_offline.append(rec_off)

            for temp in args.temps:
                if (gkey, slabel, float(temp)) in cached_on:
                    per_run_online.append(cached_on[(gkey, slabel, float(temp))])
                    continue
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
                per_run_online.append(rec)
                print(
                    f"  [T={temp:4.2f}] {gkey:28s} {slabel:8s} ({rec['eval_sec']:4.1f}s) | "
                    f"WR={rec['win_rate']*100:5.1f}% (vsBC={rec['wr_by_opp'].get('stage2_bc',0)*100:5.1f}%) | "
                    f"RAW APP={rec['mean_app']:.3f} ({rec['mean_apm']:5.1f} APM) | "
                    f"JS_core={rec['js_core_mean']:.4f} JS_well={rec['js_well']:.4f} Turing={rec['turing_acc']*100:5.1f}%",
                    flush=True,
                )
    finally:
        vec.close()

    # Aggregate offline by group
    off_keys = [
        "test_top1", "test_top1_safe", "test_top1_danger", "test_nll",
        "test_kl_bc", "test_kl_safe", "test_kl_danger", "test_kl_selectivity",
    ]
    grouped_offline: Dict[str, dict] = {}
    for gkey in dict.fromkeys(r["group"] for r in per_run_offline):
        runs = [r for r in per_run_offline if r["group"] == gkey]
        entry = {"n_seeds": len(runs)}
        for mk in off_keys:
            mean, std, ci = ci95_t([r[mk] for r in runs])
            entry[mk] = {"mean": mean, "std": std, "ci95": ci}
        grouped_offline[gkey] = entry

    # Aggregate online by (group, temp)
    on_keys = ["win_rate", "mean_apm", "mean_app", "mean_net_app", "js_core_mean", "js_well", "turing_acc", "mean_holes"]
    grouped_online: Dict[str, Dict[str, dict]] = {}
    for gkey in dict.fromkeys(r["group"] for r in per_run_online):
        grouped_online[gkey] = {}
        for temp in args.temps:
            runs = [r for r in per_run_online if r["group"] == gkey and r["temp"] == temp]
            entry = {"n_seeds": len(runs)}
            for mk in on_keys:
                vals = [r[mk] for r in runs if not math.isnan(r[mk])]
                mean, std, ci = ci95_t(vals)
                if len(runs) == 1 and mk == "win_rate":
                    ci = runs[0]["win_rate_ci95"]
                entry[mk] = {"mean": mean, "std": std, "ci95": ci}
            vs_bc_vals = [r["wr_by_opp"].get("stage2_bc", 0.0) for r in runs]
            m_bc, s_bc, c_bc = ci95_t(vs_bc_vals)
            entry["wr_vs_bc"] = {"mean": m_bc, "std": s_bc, "ci95": c_bc}
            grouped_online[gkey][f"{temp:g}"] = entry

    payload = {
        "config": vars(args),
        "ref_5han_raw_app": ref_all["mean_app"],
        "per_run_offline": per_run_offline,
        "per_run_online": per_run_online,
        "grouped_offline": grouped_offline,
        "grouped_online": grouped_online,
    }
    (out_dir / "eval_danger_gated.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown summary report
    md = [
        "# Danger-Gated KL-PPO / KL-GRPO Evaluation Summary",
        "",
        f"Seeds: `{args.seeds}` | Matches/eval: `{args.matches}` | Real 5han RAW APP: `{ref_all['mean_app']:.3f}`",
        "",
        "## 1. Held-Out 5han Test Fidelity: Safe (d < 0.3) vs. Crisis (d >= 0.5) Decomposition",
        "",
        "| Model | Seeds | Test Top-1 (%) | Safe Top-1 (%) | Crisis Top-1 (%) | Test NLL | KL_safe (↓) | KL_danger | Selectivity (dng/safe) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, e in grouped_offline.items():
        md.append(
            f"| `{gkey}` | {e['n_seeds']} | **{e['test_top1']['mean']*100:.2f}** | "
            f"{e['test_top1_safe']['mean']*100:.2f} | {e['test_top1_danger']['mean']*100:.2f} | "
            f"{e['test_nll']['mean']:.4f} | **{e['test_kl_safe']['mean']:.4f}** | "
            f"{e['test_kl_danger']['mean']:.4f} | **{e['test_kl_selectivity']['mean']:.2f}x** |"
        )

    for temp in args.temps:
        t_label = "Greedy (T=0.0)" if temp == 0 else f"T={temp:g}"
        md.extend([
            "",
            f"## 2. Online 1v1 Evaluation ({t_label}, 3.5 PPS, Official RAW APP/APM)",
            "",
            "| Model | Seeds | Win Rate (%) | vs pi_BC (%) | RAW APM | RAW APP | JS_core (↓) | JS_well (↓) | Turing Acc (%) | Mean Holes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for gkey, by_t in grouped_online.items():
            e = by_t[f"{temp:g}"]
            md.append(
                f"| `{gkey}` | {e['n_seeds']} | **{e['win_rate']['mean']*100:.1f} ± {e['win_rate']['ci95']*100:.1f}** | "
                f"{e['wr_vs_bc']['mean']*100:.1f} | {e['mean_apm']['mean']:.1f} | **{e['mean_app']['mean']:.3f}** | "
                f"**{e['js_core_mean']['mean']:.4f}** | {e['js_well']['mean']:.4f} | "
                f"{e['turing_acc']['mean']*100:.1f} | {e['mean_holes']['mean']:.2f} |"
            )

    (out_dir / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_safe_vs_danger_and_pareto(grouped_offline, grouped_online, out_dir / "figures" / "safe_vs_danger_kl.png")
    print(f"[DG Eval] Saved summary, JSON, and figure to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
