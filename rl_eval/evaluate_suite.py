"""Comprehensive 1v1 + Offline + Style Fidelity + 95% CI Evaluation & Plotting Suite.

Evaluates:
  - Baselines: Pure BC (v3 scratch), Stage 1 Pretrain (v29 pi_base), Stage 2 BC (pi_BC)
  - All 15 RL runs: Pure PPO (beta=0), KL-PPO (beta in {0.02, 0.08, 0.25}), KL-GRPO (beta=0.08) x 3 seeds
Generates:
  - results/eval_summary.json
  - results/summary_table.md
  - results/figures/{pareto_winrate_vs_style,training_curves,well_and_clear_distributions,algo_comparison}.png
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import CachedReplayDataset, collate_tetris_batch
from inference import load_model
from rl_algo.actor_critic import exact_categorical_kl
from rl_env.vec_env import AsyncVec1v1Env
from rl_eval.style_metrics import (
    CLEAR_KEYS,
    aggregate_episode_style,
    compute_style_divergence,
    compute_turing_accuracy,
    extract_5han_reference_style,
)
from split_protocol import read_split_reference, split_with_reference


def load_test_data(data_dir: str, split_ref: str, cache_dir: str = "data/cache"):
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    ds = CachedReplayDataset(paths, cache_dir=cache_dir, username="5han")
    ds.sources = [{"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    ref = read_split_reference(split_ref)
    indices, split_groups = split_with_reference(ds, ref, "5han")
    test_loader = DataLoader(
        Subset(ds, indices["test"]),
        batch_size=128,
        shuffle=False,
        collate_fn=collate_tetris_batch,
        num_workers=0,
    )
    return ds, indices, split_groups, test_loader


@torch.inference_mode()
def eval_offline_test(model, ref_bc, test_loader, device) -> dict:
    model.eval()
    ref_bc.eval()
    total = top1 = top3 = 0
    nll_sum = kl_sum = ent_sum = 0.0
    for batch in test_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        out = model(**batch)
        ref_out = ref_bc(**batch)
        logits = out["logits"]
        mask = batch["cand_mask"]
        safe = logits.masked_fill(~mask, -1e9)
        log_p = F.log_softmax(safe, dim=-1)
        probs = log_p.exp().masked_fill(~mask, 0.0)
        nll_sum += F.nll_loss(log_p, target, reduction="sum").item()
        kl_sum += exact_categorical_kl(logits, ref_out["logits"], mask).sum().item()
        ent_sum += (-(probs * log_p.masked_fill(~mask, 0.0)).sum(dim=-1)).sum().item()
        top1 += (logits.argmax(dim=-1) == target).sum().item()
        k3 = min(3, logits.shape[-1])
        top3 += (logits.topk(k3, dim=-1).indices == target[:, None]).any(dim=-1).sum().item()
        total += target.numel()
    return {
        "test_samples": total,
        "test_top1": top1 / max(1, total),
        "test_top3": top3 / max(1, total),
        "test_nll": nll_sum / max(1, total),
        "test_kl_bc": kl_sum / max(1, total),
        "test_entropy": ent_sum / max(1, total),
    }


@torch.inference_mode()
def eval_online_suite(
    model,
    opp_models: Dict[str, torch.nn.Module],
    vec: AsyncVec1v1Env,
    device: torch.device,
    match_specs: List[Tuple[int, str, float, float]],
    agent_temp: float = 1.0,
    opp_temp: float = 0.70,
) -> Tuple[dict, List[dict]]:
    """Run fixed test suite of 1v1 matches and return aggregated metrics + raw episode infos."""
    model.eval()
    num_envs = vec.num_envs
    completed = []
    idx = 0
    total = len(match_specs)

    while idx < total:
        batch_n = min(num_envs, total - idx)
        specs = []
        active = [False] * num_envs
        for slot in range(num_envs):
            if slot < batch_n:
                specs.append(match_specs[idx + slot])
                active[slot] = True
            else:
                specs.append(match_specs[0])
        idx += batch_n

        obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=opp_temp)
        while any(active):
            act_indices = [i for i in range(num_envs) if active[i]]
            batch = collate_tetris_batch([obs_list[i] for i in act_indices])
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = model(**batch)["logits"]
            if agent_temp <= 0:
                chosen = logits.argmax(dim=-1).cpu().tolist()
            else:
                probs = torch.softmax(logits / agent_temp, dim=-1)
                chosen = torch.multinomial(probs, 1).squeeze(-1).cpu().tolist()
            actions = [0] * num_envs
            for slot, a in zip(act_indices, chosen):
                actions[slot] = a
            obs_list, _, dones, infos = vec.step_agents(
                actions, opp_models, device, opp_temperature=opp_temp, active_mask=active
            )
            for slot in act_indices:
                if dones[slot]:
                    completed.append(infos[slot])
                    active[slot] = False

    by_opp: Dict[str, List[float]] = {}
    for c in completed:
        by_opp.setdefault(c["opp_kind"], []).append(c["win"])

    wins = np.array([c["win"] for c in completed], dtype=np.float64)
    # 95% Wilson / normal CI on match-level win rate
    wr = float(wins.mean())
    wr_se = float(wins.std(ddof=1) / math.sqrt(max(1, len(wins))))
    raw_apps = [
        (c["agent_telemetry"]["attack_sent"] + c["agent_telemetry"]["garbage_canceled"])
        / max(1, c["agent_telemetry"]["pieces"])
        for c in completed
    ]
    raw_apms = [
        (c["agent_telemetry"]["attack_sent"] + c["agent_telemetry"]["garbage_canceled"])
        / max(1e-6, c["duration_sec"] / 60.0)
        for c in completed
    ]
    summary = {
        "matches": len(completed),
        "win_rate": wr,
        "win_rate_ci95": 1.96 * wr_se,
        "wr_by_opp": {k: float(np.mean(v)) for k, v in by_opp.items()},
        "mean_pieces": float(np.mean([c["agent_telemetry"]["pieces"] for c in completed])),
        "mean_apm": float(np.mean(raw_apms)),
        "mean_app": float(np.mean(raw_apps)),
        "mean_net_apm": float(np.mean([
            c.get("agent_net_apm", c["agent_telemetry"]["attack_sent"] / max(1e-6, c["duration_sec"] / 60.0))
            for c in completed
        ])),
        "mean_net_app": float(np.mean([
            c.get("agent_net_app", c["agent_telemetry"]["attack_sent"] / max(1, c["agent_telemetry"]["pieces"]))
            for c in completed
        ])),
        "mean_vs": float(np.mean([c["agent_vs"] for c in completed])),
        "mean_holes": float(np.mean([c["agent_telemetry"]["mean_holes"] for c in completed])),
        "mean_height": float(np.mean([c["agent_telemetry"]["mean_height"] for c in completed])),
        "mean_max_b2b": float(np.mean([c["agent_telemetry"]["max_b2b"] for c in completed])),
    }
    return summary, completed


def ci95_t(values: List[float]) -> Tuple[float, float, float]:
    """Return (mean, std, half_width_95ci) using Student-t for small seed counts (n=3)."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) <= 1:
        return mean, 0.0, 0.0
    std = float(arr.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return mean, std, t_crit * std / math.sqrt(len(arr))


def build_test_match_specs(n_total: int = 192, base_seed: int = 500000) -> List[Tuple[int, str, float, float]]:
    """Fixed challenging 1v1 test opponent pool (3 equal groups):
      - 64 vs Stage 2 pi_BC mirror (3.5 vs 3.5 PPS, opp_temp=0.70)
      - 64 vs Stage 1 pi_base v29  (3.5 vs 3.6 PPS, opp_temp=0.70)
      - 32 vs Fast Heuristic Aggro (3.5 vs 4.8 PPS)
      - 32 vs Fast Heuristic Downstack (3.5 vs 4.8 PPS)
    """
    n_bc = n_total // 3
    n_base = n_total // 3
    n_rem = n_total - n_bc - n_base
    n_agg = n_rem // 2
    n_ds = n_rem - n_agg

    specs = []
    s = base_seed
    for _ in range(n_bc):
        specs.append((s, "stage2_bc", 3.5, 3.5)); s += 1
    for _ in range(n_base):
        specs.append((s, "base_bc", 3.5, 3.6)); s += 1
    for _ in range(n_agg):
        specs.append((s, "heuristic_aggro", 3.5, 4.8)); s += 1
    for _ in range(n_ds):
        specs.append((s, "heuristic_downstack", 3.5, 4.8)); s += 1
    return specs


def generate_figures(summary: dict, ref_style: dict, rl_root: Path, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    groups = summary["grouped"]
    order = [
        ("pure_bc_scratch", "Pure BC (5han only)", "#7f7f7f", "s"),
        ("stage1_base", "Stage 1 Pretrain (v29)", "#8c564b", "^"),
        ("stage2_bc", "Stage 2 BC (pi_BC)", "#1f77b4", "D"),
        ("ppo_beta0", "Pure PPO (beta=0)", "#d62728", "o"),
        ("ppo_beta0.02", "KL-PPO (beta=0.02)", "#ff7f0e", "o"),
        ("ppo_beta0.08", "KL-PPO (beta=0.08)", "#2ca02c", "o"),
        ("ppo_beta0.25", "KL-PPO (beta=0.25)", "#17becf", "o"),
        ("grpo_beta0.08", "KL-GRPO (beta=0.08)", "#9467bd", "P"),
    ]
    present = [(k, lbl, col, mk) for k, lbl, col, mk in order if k in groups]

    # 1. Pareto Frontier: Win Rate vs Style JS Divergence & vs 5han Test Top-1
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Win Rate vs Style JS Divergence (lower JS = better fidelity)
    ax = axes[0]
    kl_pts = []
    for k, lbl, col, mk in present:
        g = groups[k]
        x, x_ci = g["js_core_mean"]["mean"], g["js_core_mean"]["ci95"]
        y, y_ci = g["win_rate"]["mean"] * 100, g["win_rate"]["ci95"] * 100
        ax.errorbar(x, y, xerr=x_ci, yerr=y_ci, fmt=mk, color=col, markersize=9, capsize=4, label=lbl)
        if k.startswith("ppo_beta"):
            kl_pts.append((x, y))
    if len(kl_pts) >= 2:
        kl_pts.sort()
        ax.plot([p[0] for p in kl_pts], [p[1] for p in kl_pts], "--", color="#555555", alpha=0.6, linewidth=1.2)
    ax.set_xlabel("Online Style JS Divergence vs Real 5han (Lower = More Faithful)")
    ax.set_ylabel("1v1 Win Rate (%)")
    ax.set_title("Performance vs. Online Style Fidelity (Pareto Frontier)")
    ax.invert_xaxis()
    ax.legend(fontsize=8, loc="best")

    # Right: Win Rate vs 5han Held-Out Test Top-1 Accuracy
    ax = axes[1]
    kl_pts2 = []
    for k, lbl, col, mk in present:
        g = groups[k]
        x, x_ci = g["test_top1"]["mean"] * 100, g["test_top1"]["ci95"] * 100
        y, y_ci = g["win_rate"]["mean"] * 100, g["win_rate"]["ci95"] * 100
        ax.errorbar(x, y, xerr=x_ci, yerr=y_ci, fmt=mk, color=col, markersize=9, capsize=4, label=lbl)
        if k.startswith("ppo_beta"):
            kl_pts2.append((x, y))
    if len(kl_pts2) >= 2:
        kl_pts2.sort()
        ax.plot([p[0] for p in kl_pts2], [p[1] for p in kl_pts2], "--", color="#555555", alpha=0.6, linewidth=1.2)
    ax.set_xlabel("Held-Out 5han Test Top-1 Accuracy (%) (Higher = More Faithful)")
    ax.set_ylabel("1v1 Win Rate (%)")
    ax.set_title("1v1 Win Rate vs. Offline 5han Move Fidelity")
    ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_winrate_vs_style.png", dpi=180)
    plt.close(fig)

    # 2. Multi-seed Training Curves
    rl_groups = [
        ("ppo_beta0", "Pure PPO (beta=0)", "#d62728"),
        ("ppo_beta0.02", "KL-PPO (beta=0.02)", "#ff7f0e"),
        ("ppo_beta0.08", "KL-PPO (beta=0.08)", "#2ca02c"),
        ("ppo_beta0.25", "KL-PPO (beta=0.25)", "#17becf"),
        ("grpo_beta0.08", "KL-GRPO (beta=0.08)", "#9467bd"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics_spec = [
        ("eval_win_rate", "Validation 1v1 Win Rate (%)", 100.0),
        ("val_top1", "5han Validation Top-1 (%)", 100.0),
        ("val_kl_bc", "Exact KL(pi_theta || pi_BC)", 1.0),
    ]
    for gkey, lbl, col in rl_groups:
        # Find seed histories
        hists = []
        for s in (42, 100, 2026):
            hp = rl_root / f"{gkey}_seed{s}" / "history.json"
            if hp.exists():
                hists.append(json.loads(hp.read_text(encoding="utf-8")))
        if not hists:
            continue
        for ax, (mkey, ylabel, scale) in zip(axes, metrics_spec):
            # Collect eval points across seeds by eval index
            series = []
            xs_ref = None
            for h in hists:
                pts = [(row["total_steps"] / 1000.0, row[mkey] * scale) for row in h if mkey in row]
                if pts:
                    if xs_ref is None or len(pts) < len(xs_ref):
                        xs_ref = [p[0] for p in pts]
                    series.append([p[1] for p in pts])
            if not series or not xs_ref:
                continue
            min_len = min(len(s) for s in series)
            mat = np.array([s[:min_len] for s in series], dtype=np.float64)
            xs = np.array(xs_ref[:min_len])
            mean = mat.mean(axis=0)
            std = mat.std(axis=0, ddof=1) if len(series) > 1 else np.zeros_like(mean)
            ax.plot(xs, mean, color=col, linewidth=2.0, label=lbl)
            if len(series) > 1:
                ax.fill_between(xs, mean - std, mean + std, color=col, alpha=0.18)
            ax.set_xlabel("Agent Environment Steps (x1,000)")
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)
    axes[0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=180)
    plt.close(fig)

    # 3. Well Column & Clear Type Distribution Comparison vs Real 5han
    comp_keys = [
        ("stage2_bc", "Stage 2 BC", "#1f77b4"),
        ("ppo_beta0", "Pure PPO (beta=0)", "#d62728"),
        ("ppo_beta0.08", "KL-PPO (beta=0.08)", "#2ca02c"),
        ("grpo_beta0.08", "KL-GRPO (beta=0.08)", "#9467bd"),
    ]
    comp_keys = [(k, l, c) for k, l, c in comp_keys if k in groups]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    # Well Column Histogram
    ax = axes[0]
    cols = np.arange(10)
    width = 0.8 / (len(comp_keys) + 1)
    ref_w = ref_style["well_counts"] / max(1.0, ref_style["well_counts"].sum()) * 100.0
    ax.bar(cols - 0.4 + width * 0.5, ref_w, width=width, color="#222222", label="Real 5han (Human)")
    for idx_m, (k, lbl, col) in enumerate(comp_keys, start=1):
        w_dist = np.array(groups[k]["well_dist_mean"]) * 100.0
        ax.bar(cols - 0.4 + width * (idx_m + 0.5), w_dist, width=width, color=col, label=lbl, alpha=0.88)
    ax.set_xticks(cols)
    ax.set_xlabel("Well Column Index (0=Left .. 9=Right)")
    ax.set_ylabel("Frequency (%)")
    ax.set_title("Well Column Preference (Asymmetric 5-4 / 6-3 vs Drift)")
    ax.legend(fontsize=8)

    # Clear Type Distribution (Top 7 clear types)
    ax = axes[1]
    top_clears = ["Line-1", "Line-2", "Line-4", "TSpin-1", "TSpin-2", "Mini-1", "Mini-2"]
    c_indices = [CLEAR_KEYS.index(c) for c in top_clears]
    xs = np.arange(len(top_clears))
    ref_c = ref_style["clear_counts"] / max(1.0, ref_style["clear_counts"].sum()) * 100.0
    ax.bar(xs - 0.4 + width * 0.5, ref_c[c_indices], width=width, color="#222222", label="Real 5han (Human)")
    for idx_m, (k, lbl, col) in enumerate(comp_keys, start=1):
        c_dist = np.array(groups[k]["clear_dist_mean"]) * 100.0
        ax.bar(xs - 0.4 + width * (idx_m + 0.5), c_dist[c_indices], width=width, color=col, label=lbl, alpha=0.88)
    ax.set_xticks(xs)
    ax.set_xticklabels(top_clears, rotation=20)
    ax.set_ylabel("Share of Clears (%)")
    ax.set_title("Line Clear & Spin Distribution Comparison")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "well_and_clear_distributions.png", dpi=180)
    plt.close(fig)

    # 4. Algorithm & Metric Bar Comparison (Win Rate, APM, Turing Acc)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    labels = [lbl for _, lbl, _, _ in present]
    colors = [col for _, _, col, _ in present]
    xs = np.arange(len(present))

    for ax, (mkey, title, scale, hline) in zip(
        axes,
        [
            ("win_rate", "1v1 Win Rate (%)", 100.0, 50.0),
            ("mean_apm", "1v1 Attack Per Minute (APM)", 1.0, None),
            ("turing_acc", "Style Turing Classifier Acc (%) [50%=Ideal]", 100.0, 50.0),
        ],
    ):
        means = [groups[k][mkey]["mean"] * scale for k, _, _, _ in present]
        cis = [groups[k][mkey]["ci95"] * scale for k, _, _, _ in present]
        ax.bar(xs, means, yerr=cis, color=colors, capsize=4, alpha=0.88)
        if hline is not None:
            ax.axhline(hline, color="black", linestyle=":", linewidth=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(fig_dir / "algo_comparison.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rl-root", default="runs/rl")
    p.add_argument("--bc-ckpt", default="runs/stage2_bc/best.pt")
    p.add_argument("--data-dir", default="data/5han_augmented")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--matches", type=int, default=192)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--agent-temp", type=float, default=1.0)
    p.add_argument("--opp-temp", type=float, default=0.70)
    p.add_argument("--ckpt-name", default="last.pt", choices=["last.pt", "best.pt"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    rl_root = Path(args.rl_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Eval] Loading 5han held-out test set & reference style profile...", flush=True)
    _, _, split_groups, test_loader = load_test_data(
        args.data_dir, "runs/5han/v3/spatial_seed42/config.json"
    )
    all_mids = split_groups["train"] + split_groups["validation"] + split_groups["test"]
    ref_all = extract_5han_reference_style("data/cache", match_ids=all_mids)
    ref_train = extract_5han_reference_style("data/cache", match_ids=split_groups["train"])
    ref_held = extract_5han_reference_style("data/cache", match_ids=split_groups["validation"] + split_groups["test"])
    human_floor_js = compute_style_divergence(ref_held, ref_train)
    human_floor_turing = compute_turing_accuracy(ref_held["round_vectors"], ref_train["round_vectors"])
    print(
        f"[Eval] Real 5han reference: {ref_all['rounds']} rounds, {ref_all['moves']} moves | "
        f"Human-vs-Human floor: JS_core={human_floor_js['js_core_mean']:.4f}, Turing={human_floor_turing*100:.1f}%",
        flush=True,
    )

    ref_bc = load_model(args.bc_ckpt, device=device)
    base_v29 = load_model("runs/5han/v29/archive_pretrain_seed42/best.pt", device=device)
    opp_models = {"stage2_bc": ref_bc, "base_bc": base_v29}

    # Build list of (group_key, seed_label, ckpt_path)
    targets: List[Tuple[str, str, Path]] = [
        ("pure_bc_scratch", "seed42", Path("runs/5han/v3/spatial_seed42/best.pt")),
        ("stage1_base", "seed42", Path("runs/5han/v29/archive_pretrain_seed42/best.pt")),
        ("stage2_bc", "seed42", Path(args.bc_ckpt)),
    ]
    rl_conditions = [
        "ppo_beta0",
        "ppo_beta0.02",
        "ppo_beta0.08",
        "ppo_beta0.25",
        "grpo_beta0.08",
    ]
    for cond in rl_conditions:
        for s in (42, 100, 2026):
            cp = rl_root / f"{cond}_seed{s}" / args.ckpt_name
            if cp.exists():
                targets.append((cond, f"seed{s}", cp))

    match_specs = build_test_match_specs(args.matches)
    vec = AsyncVec1v1Env(
        num_envs=args.num_envs,
        num_workers=args.num_workers,
        env_kwargs={"max_pieces": 260, "agent_pps": 3.5},
    )

    per_run = []
    try:
        for gkey, slabel, cp in targets:
            t0 = time.perf_counter()
            model = load_model(str(cp), device=device)
            off_m = eval_offline_test(model, ref_bc, test_loader, device)
            on_m, episodes = eval_online_suite(
                model, opp_models, vec, device, match_specs,
                agent_temp=args.agent_temp, opp_temp=args.opp_temp,
            )
            ai_style = aggregate_episode_style(episodes)
            js_m = compute_style_divergence(ai_style, ref_all)
            turing = compute_turing_accuracy(ai_style["round_vectors"], ref_all["round_vectors"])

            well_dist = (ai_style["well_counts"] / max(1.0, ai_style["well_counts"].sum())).tolist()
            clear_dist = (ai_style["clear_counts"] / max(1.0, ai_style["clear_counts"].sum())).tolist()

            rec = {
                "group": gkey,
                "seed": slabel,
                "checkpoint": str(cp),
                **off_m,
                **on_m,
                **js_m,
                "turing_acc": turing,
                "hold_rate": ai_style["hold_rate"],
                "well_dist": well_dist,
                "clear_dist": clear_dist,
                "eval_sec": round(time.perf_counter() - t0, 1),
            }
            per_run.append(rec)
            print(
                f"[Eval] {gkey:16s} {slabel:8s} ({rec['eval_sec']:4.1f}s) | "
                f"WR={rec['win_rate']*100:5.1f}% (vsBC={rec['wr_by_opp'].get('stage2_bc',0)*100:4.1f}% "
                f"vsV29={rec['wr_by_opp'].get('base_bc',0)*100:4.1f}%) | "
                f"APM={rec['mean_apm']:5.1f} APP={rec['mean_app']:.3f} | "
                f"TestTop1={rec['test_top1']*100:5.2f}% KL={rec['test_kl_bc']:.4f} | "
                f"JS_core={rec['js_core_mean']:.4f} Turing={rec['turing_acc']*100:5.1f}%",
                flush=True,
            )
    finally:
        vec.close()

    # Aggregate across seeds with 95% CI
    grouped = {}
    metric_keys = [
        "win_rate", "mean_apm", "mean_app", "mean_vs", "mean_pieces", "mean_holes",
        "test_top1", "test_top3", "test_nll", "test_kl_bc",
        "js_clear", "js_well", "js_opener", "js_core_mean", "js_all5_mean", "turing_acc",
    ]
    for gkey in dict.fromkeys(r["group"] for r in per_run):
        runs = [r for r in per_run if r["group"] == gkey]
        g_entry = {"n_seeds": len(runs)}
        for mk in metric_keys:
            vals = [r[mk] for r in runs if not math.isnan(r[mk])]
            mean, std, ci = ci95_t(vals)
            # For single-checkpoint baselines, use match-level CI for win_rate
            if len(runs) == 1 and mk == "win_rate":
                ci = runs[0]["win_rate_ci95"]
            g_entry[mk] = {"mean": mean, "std": std, "ci95": ci}
        g_entry["wr_vs_bc"] = float(np.mean([r["wr_by_opp"].get("stage2_bc", 0.0) for r in runs]))
        g_entry["wr_vs_v29"] = float(np.mean([r["wr_by_opp"].get("base_bc", 0.0) for r in runs]))
        g_entry["wr_vs_aggro"] = float(np.mean([r["wr_by_opp"].get("heuristic_aggro", 0.0) for r in runs]))
        g_entry["wr_vs_downstack"] = float(np.mean([r["wr_by_opp"].get("heuristic_downstack", 0.0) for r in runs]))
        g_entry["well_dist_mean"] = np.mean([r["well_dist"] for r in runs], axis=0).tolist()
        g_entry["clear_dist_mean"] = np.mean([r["clear_dist"] for r in runs], axis=0).tolist()
        grouped[gkey] = g_entry

    summary = {
        "eval_config": vars(args),
        "human_floor": {
            **human_floor_js,
            "turing_acc": human_floor_turing,
            "ref_5han_app": ref_all["mean_app"],
            "ref_5han_hold_rate": ref_all["hold_rate"],
        },
        "per_run": per_run,
        "grouped": grouped,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write clean Markdown report table
    lines = [
        "# TETR.IO 1v1 Style-Preserving RL Evaluation Summary (Mean ± 95% CI across seeds)",
        "",
        f"Test suite: {args.matches} fixed matches/run (64 vs Stage 2 BC, 64 vs Stage 1 v29, 32 vs Fast Aggro, 32 vs Fast Downstack). "
        f"Human 5han Train-vs-HeldOut floor: JS_core={human_floor_js['js_core_mean']:.4f}, Turing={human_floor_turing*100:.1f}%.",
        "",
        "| Model | Seeds | Win Rate (%) | vs pi_BC (%) | APM | APP | 5han Test Top-1 (%) | KL(pi‖pi_BC) | JS_core (↓) | JS_well (↓) | Turing Acc (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, g in grouped.items():
        wr = f"{g['win_rate']['mean']*100:.1f} ± {g['win_rate']['ci95']*100:.1f}"
        t1 = f"{g['test_top1']['mean']*100:.2f} ± {g['test_top1']['ci95']*100:.2f}"
        kl = f"{g['test_kl_bc']['mean']:.4f} ± {g['test_kl_bc']['ci95']:.4f}"
        jsc = f"{g['js_core_mean']['mean']:.4f} ± {g['js_core_mean']['ci95']:.4f}"
        jsw = f"{g['js_well']['mean']:.4f}"
        tur = f"{g['turing_acc']['mean']*100:.1f} ± {g['turing_acc']['ci95']*100:.1f}"
        lines.append(
            f"| `{gkey}` | {g['n_seeds']} | **{wr}** | {g['wr_vs_bc']*100:.1f} | "
            f"{g['mean_apm']['mean']:.1f} | {g['mean_app']['mean']:.3f} | {t1} | {kl} | {jsc} | {jsw} | {tur} |"
        )
    (out_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    generate_figures(summary, ref_all, rl_root, out_dir / "figures")
    print(f"[Eval] Saved summary, table, and 4 figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
