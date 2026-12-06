"""Master v3 Evaluation Suite: Strong X+ 1v1 (Greedy T=0.0 Main), Season 2 X+ Style Metrics,
Nonlinear Turing Test (LR / RF / GB vs Human Floor), 4-Phase Held-Out Test, and 95% CI Plots.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
from torch.utils.data import DataLoader, Subset

from inference import load_model
from rl_algo.actor_critic import exact_categorical_kl
from rl_algo.danger_gate import compute_danger_score
from rl_env.vec_env import AsyncVec1v1Env
from rl_eval.diagnose_4phase import (
    build_or_load_test_phase_meta,
    build_phase_masks,
    evaluate_model_4phase,
)
from rl_eval.style_metrics import (
    aggregate_episode_xplus_style,
    compute_turing_suite,
    compute_xplus_divergence,
    extract_5han_xplus_reference,
)
from split_protocol import read_split_reference
from v4_features import CachedReplayDatasetV4, collate_v4_batch, split_v4_with_reference


def ci95_t(values: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if n == 1:
        return mean, 0.0, 0.0
    std = float(arr.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, std, t_crit * std / math.sqrt(n)


def build_xplus_test_specs(matches: int = 192, base_seed: int = 800000) -> List[Tuple[int, str, float, float]]:
    """192 fixed challenging X+ 1v1 matches:
    64 vs Stage 2 BC v3 (@3.5 PPS, T=0.20), 64 vs Stage 1 v29 (@3.6 PPS, T=0.30),
    32 vs Clean Spike Heuristic (@4.8 PPS), 32 vs Downstack Heuristic (@4.8 PPS).
    """
    n_bc = matches // 3
    n_v29 = matches // 3
    rem = matches - n_bc - n_v29
    n_sp = rem // 2
    n_ds = rem - n_sp
    specs: List[Tuple[int, str, float, float]] = []
    s = base_seed
    for _ in range(n_bc):
        specs.append((s, "stage2_bc", 3.5, 3.5)); s += 1
    for _ in range(n_v29):
        specs.append((s, "base_bc", 3.5, 3.6)); s += 1
    for _ in range(n_sp):
        specs.append((s, "heuristic_spike", 3.5, 4.8)); s += 1
    for _ in range(n_ds):
        specs.append((s, "heuristic_downstack", 3.5, 4.8)); s += 1
    return specs


@torch.inference_mode()
def eval_online_xplus_suite(
    model,
    opp_models: Dict[str, torch.nn.Module],
    vec: AsyncVec1v1Env,
    device: torch.device,
    match_specs: List[Tuple[int, str, float, float]],
    agent_temp: float = 0.0,
    opp_temps: Optional[Dict[str, float]] = None,
) -> Tuple[dict, List[dict]]:
    model.eval()
    num_envs = vec.num_envs
    completed = []
    idx = 0
    total = len(match_specs)
    ot = opp_temps or {"stage2_bc": 0.20, "base_bc": 0.30}

    while idx < total:
        batch_n = min(num_envs, total - idx)
        specs = [match_specs[idx + slot] if slot < batch_n else match_specs[0] for slot in range(num_envs)]
        active = [slot < batch_n for slot in range(num_envs)]
        idx += batch_n

        obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=ot)
        while any(active):
            act_indices = [i for i in range(num_envs) if active[i]]
            batch = collate_v4_batch([obs_list[i] for i in act_indices])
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
                actions, opp_models, device, opp_temperature=ot, active_mask=active
            )
            for slot in act_indices:
                if dones[slot]:
                    completed.append(infos[slot])
                    active[slot] = False

    by_opp: Dict[str, List[float]] = {}
    for c in completed:
        by_opp.setdefault(c["opp_kind"], []).append(c["win"])
    wins = np.array([c["win"] for c in completed], dtype=np.float64)
    wr = float(wins.mean())
    wr_se = float(wins.std(ddof=1) / math.sqrt(max(1, len(wins))))
    all_h = [r[4] for c in completed for r in c["agent_telemetry"].get("step_records", [])]
    pct_h_ge14 = float(np.mean([h >= 14 for h in all_h])) if all_h else 0.0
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
        "mean_net_app": float(np.mean([c.get("agent_net_app", c["agent_app"]) for c in completed])),
        "mean_pieces": float(np.mean([c["agent_telemetry"]["pieces"] for c in completed])),
        "mean_height": float(np.mean([c["agent_telemetry"]["mean_height"] for c in completed])),
        "pct_h_ge14": pct_h_ge14,
        "mean_holes": float(np.mean([c["agent_telemetry"]["mean_holes"] for c in completed])),
        "mean_max_b2b": float(np.mean([c["agent_telemetry"]["max_b2b"] for c in completed])),
    }
    return summary, completed


@torch.inference_mode()
def eval_offline_safe_crisis_kl(model, ref_bc, test_loader, device, h0: float = 10.0, g0: float = 4.0) -> dict:
    model.eval()
    ref_bc.eval()
    safe_n = crisis_n = 0
    safe_kl = crisis_kl = 0.0
    for batch in test_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch.pop("target_idx", None)
        logits = model(**batch)["logits"]
        ref_logits = ref_bc(**batch)["logits"]
        mask = batch["cand_mask"]
        kl_vec = exact_categorical_kl(logits, ref_logits, mask)
        d_vec, _ = compute_danger_score(batch["board"], batch["incoming_garbage"], mode="sigmoid", h0=h0, g0=g0, k0=10.0)
        sm = d_vec < 0.3
        cm = d_vec >= 0.5
        if sm.any():
            safe_n += int(sm.sum().item())
            safe_kl += float(kl_vec[sm].sum().item())
        if cm.any():
            crisis_n += int(cm.sum().item())
            crisis_kl += float(kl_vec[cm].sum().item())
    ks = safe_kl / max(1, safe_n)
    kc = crisis_kl / max(1, crisis_n)
    return {
        "kl_safe": ks,
        "kl_crisis": kc,
        "kl_selectivity": kc / max(1e-6, ks) if ks > 1e-6 else 0.0,
    }


def plot_v3_figures(grouped_online: dict, grouped_off: dict, ref_5han: dict, human_floor: dict, fig_dir: Path, main_t: str = "0", bc_label: str = "BC_v3"):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.3})

    keys = [k for k in grouped_online if main_t in grouped_online[k]]
    if not keys:
        return
    cmap = plt.get_cmap("tab10")
    colors = {k: cmap(i % 10) for i, k in enumerate(keys)}

    # 1. Pareto Frontier: Greedy Win Rate vs JS_xplus & vs Nonlinear Turing Mean
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    for k in keys:
        e = grouped_online[k][main_t]
        mk = "*" if ("dg_" in k or "gail" in k) else ("D" if "bc" in k else "o")
        ms = 13 if mk == "*" else 8
        axes[0].errorbar(
            e["js_xplus_mean"]["mean"], e["win_rate"]["mean"] * 100,
            xerr=e["js_xplus_mean"]["ci95"], yerr=e["win_rate"]["ci95"] * 100,
            fmt=mk, color=colors[k], markersize=ms, capsize=4, label=k,
        )
        axes[1].errorbar(
            e["turing_mean"]["mean"] * 100, e["win_rate"]["mean"] * 100,
            xerr=e["turing_mean"]["ci95"] * 100, yerr=e["win_rate"]["ci95"] * 100,
            fmt=mk, color=colors[k], markersize=ms, capsize=4, label=k,
        )
    axes[0].axvline(human_floor["js_xplus_mean"], color="#222222", linestyle="--", label=f"5han Floor ({human_floor['js_xplus_mean']:.4f})")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Season 2 X+ Style JS Divergence (Right = More Faithful)")
    axes[0].set_ylabel(f"X+ 1v1 Win Rate (%) [T={main_t}]")
    axes[0].set_title("X+ Win Rate vs. Season 2 Playstyle Fidelity")
    axes[0].legend(fontsize=7.5, loc="lower left")

    axes[1].axvline(human_floor["turing_mean"] * 100, color="#222222", linestyle="--", label=f"5han Floor ({human_floor['turing_mean']*100:.1f}%)")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Nonlinear Turing Mean Acc (LR/RF/GB %) [50%=Ideal]")
    axes[1].set_ylabel(f"X+ 1v1 Win Rate (%) [T={main_t}]")
    axes[1].set_title("X+ Win Rate vs. Nonlinear Style Turing Test")
    axes[1].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "pareto_xplus.png", dpi=180)
    plt.close(fig)

    # 2. Turing Suite Breakdown (LR vs RF vs GB)
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    x = np.arange(len(keys))
    w = 0.25
    for idx_m, (mk, lbl, col) in enumerate([
        ("turing_lr", "LogisticRegression", "#1f77b4"),
        ("turing_rf", "RandomForest (Nonlinear)", "#ff7f0e"),
        ("turing_gb", "GradientBoosting (Nonlinear)", "#2ca02c"),
    ]):
        vals = [grouped_online[k][main_t][mk]["mean"] * 100 for k in keys]
        cis = [grouped_online[k][main_t][mk]["ci95"] * 100 for k in keys]
        ax.bar(x + (idx_m - 1) * w, vals, w, yerr=cis, capsize=3, color=col, label=lbl)
    ax.axhline(human_floor["turing_mean"] * 100, color="#222222", linestyle="--", linewidth=1.4, label=f"Human Floor ({human_floor['turing_mean']*100:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=24, ha="right", fontsize=8.2)
    ax.set_ylabel("5-Fold CV Discriminator Accuracy (%) [Lower = Better]")
    ax.set_title(f"Linear & Nonlinear Style Turing Test (T={main_t}, Season 2 X+ 32-Dim Vectors)")
    ax.legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "turing_lr_rf_gb.png", dpi=180)
    plt.close(fig)

    # 3. X+ Tactical Fingerprint Comparison (B2B Retention, Surge Size, 4-pc Burst, Skirmish Cancel)
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4))
    specs = [
        ("b2b_retention_ai", "B2B>=4 Retention (%)", 100.0, ref_5han["b2b_retention_rate"] * 100.0),
        ("surge_size_ai", "Mean Surge Size", 1.0, ref_5han["surge_size_mean"]),
        ("burst4_max_ai", "4-Piece Max Burst", 1.0, ref_5han["burst4_max_mean"]),
        ("skirmish_cancel_ai", "Inc>=4 Cancel Rate (%)", 100.0, ref_5han["skirmish_cancel_rate"] * 100.0),
    ]
    for ax, (mk, title, sc, ref_v) in zip(axes, specs):
        vals = [grouped_online[k][main_t][mk]["mean"] * sc for k in keys]
        cis = [grouped_online[k][main_t][mk]["ci95"] * sc for k in keys]
        ax.bar(x, vals, yerr=cis, capsize=3, color=[colors[k] for k in keys], alpha=0.88)
        ax.axhline(ref_v, color="#111111", linestyle="--", linewidth=1.5, label=f"Real 5han ({ref_v:.1f})")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=32, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "xplus_tactical_profile.png", dpi=180)
    plt.close(fig)

    # 4. Safe vs Crisis KL Selectivity
    rl_keys = [k for k in keys if k in grouped_off and grouped_off[k]["kl_safe"]["mean"] > 1e-4]
    if rl_keys:
        fig, ax = plt.subplots(figsize=(12.5, 4.6))
        xr = np.arange(len(rl_keys))
        w = 0.35
        sm = [grouped_off[k]["kl_safe"]["mean"] for k in rl_keys]
        sc = [grouped_off[k]["kl_safe"]["ci95"] for k in rl_keys]
        cm = [grouped_off[k]["kl_crisis"]["mean"] for k in rl_keys]
        cc = [grouped_off[k]["kl_crisis"]["ci95"] for k in rl_keys]
        ax.bar(xr - w / 2, sm, w, yerr=sc, capsize=3, color="#1f77b4", label="Safe States (d < 0.3)")
        ax.bar(xr + w / 2, cm, w, yerr=cc, capsize=3, color="#d62728", label="Crisis States (d >= 0.5)")
        for i, k in enumerate(rl_keys):
            sel = grouped_off[k]["kl_selectivity"]["mean"]
            ax.text(xr[i], max(sm[i] + sc[i], cm[i] + cc[i]) + 0.005, f"{sel:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(xr)
        ax.set_xticklabels(rl_keys, rotation=24, ha="right", fontsize=8.2)
        ax.set_ylabel(f"Held-Out 5han KL(pi || pi_{bc_label})")
        ax.set_title("State-Conditional Policy Drift: Safe vs. Crisis Selectivity")
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "safe_vs_crisis_kl.png", dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bc-v3-ckpt", required=True)
    p.add_argument("--bc-label", default="stage2_bc_v3", help="Display label for the main BC reference checkpoint")
    p.add_argument("--extra-bc-models", nargs="*", default=None, help="Optional extra name=ckpt_path BC baselines")
    p.add_argument("--bc-v2-ckpt", default="runs/stage2_bc_expanded/best.pt")
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--rl-root", default="runs/rl_v3")
    p.add_argument("--groups", nargs="*", default=None, help="Optional subset of RL group prefixes to include")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--temps", type=float, nargs="+", default=[0.0])
    p.add_argument("--matches", type=int, default=192)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--ckpt-name", default="last.pt", choices=["last.pt", "best.pt"])
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--output-dir", default="results/v3_final")
    p.add_argument("--seed-cache-from", default=None, help="Optional prior eval_v3.json to reuse exact cached entries from")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Human reference & Train-vs-HeldOut floor
    ref_split = read_split_reference(args.split_ref)
    held_ids = ref_split["splits"]["validation"] + ref_split["splits"]["test"]
    all_files = sorted(Path(args.cache_dir).glob("league_*-5han-v4-*.npz"))
    all_ids = sorted({f.name.split("-5han-")[0].replace("league_", "") for f in all_files})
    train_ids = [m for m in all_ids if m not in set(held_ids)]
    ref_all = extract_5han_xplus_reference(args.cache_dir)
    ref_train = extract_5han_xplus_reference(args.cache_dir, match_ids=train_ids)
    ref_held = extract_5han_xplus_reference(args.cache_dir, match_ids=held_ids)
    human_floor = {
        **compute_xplus_divergence(ref_held, ref_train),
        **compute_turing_suite(ref_held["round_xplus_vectors"], ref_train["round_xplus_vectors"]),
    }

    # Test loader (v4 superset works for BOTH v3 and v4 models!)
    paths = sorted(Path(args.data_dir).glob("*.ttrm"))
    ds = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=False)
    indices, _ = split_v4_with_reference(ds, ref_split)
    test_loader = DataLoader(Subset(ds, indices["test"]), batch_size=128, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)
    phase_meta = build_or_load_test_phase_meta(args.data_dir, args.split_ref)
    phase_masks = build_phase_masks(phase_meta)

    ref_bc_v3 = load_model(args.bc_v3_ckpt, device=device)
    base_v29 = load_model(args.base_ckpt, device=device)
    opp_models = {"stage2_bc": ref_bc_v3, "base_bc": base_v29}
    opp_temps = {"stage2_bc": 0.20, "base_bc": 0.30}

    targets: List[Tuple[str, str, Path]] = [
        ("stage2_bc_v2", "seed42", Path(args.bc_v2_ckpt)),
    ]
    if args.extra_bc_models:
        for item in args.extra_bc_models:
            lbl, path_s = item.split("=", 1)
            if Path(path_s).exists():
                targets.append((lbl, "seed42", Path(path_s)))
    targets.append((args.bc_label, "seed42", Path(args.bc_v3_ckpt)))
    rl_root = Path(args.rl_root)
    if rl_root.exists():
        found_rl: Dict[Tuple[str, int], Path] = {}
        for d in sorted(p_ for p_ in rl_root.iterdir() if p_.is_dir()):
            m = re.match(r"^(.+)_seed(\d+)$", d.name)
            if not m:
                continue
            gkey, s_num = m.group(1), int(m.group(2))
            if s_num not in args.seeds:
                continue
            if args.groups and gkey not in args.groups:
                continue
            cp = d / args.ckpt_name
            if cp.exists():
                found_rl[(gkey, s_num)] = cp
        ordered_groups = args.groups if args.groups else sorted({g for g, _ in found_rl})
        for gkey in ordered_groups:
            for s_num in args.seeds:
                if (gkey, s_num) in found_rl:
                    targets.append((gkey, f"seed{s_num}", found_rl[(gkey, s_num)]))

    print(f"[v3 Eval] Evaluating {len(targets)} checkpoints | seeds={args.seeds} | temps={args.temps}", flush=True)

    json_path = out_dir / "eval_v3.json"
    cached_off, cached_on = {}, {}
    cache_sources = []
    if args.seed_cache_from and Path(args.seed_cache_from).exists():
        cache_sources.append(Path(args.seed_cache_from))
    if args.resume and json_path.exists():
        cache_sources.append(json_path)
    for src in cache_sources:
        prev = json.loads(src.read_text(encoding="utf-8"))
        for r in prev.get("per_run_offline", []):
            cached_off[(r["group"], r["seed"])] = r
        for r in prev.get("per_run_online", []):
            cached_on[(r["group"], r["seed"], float(r["temp"]))] = r
    if cached_off or cached_on:
        print(f"[v3 Eval] Loaded {len(cached_off)} offline & {len(cached_on)} online cached entries", flush=True)

    match_specs = build_xplus_test_specs(args.matches, base_seed=800000)
    vec = AsyncVec1v1Env(
        num_envs=args.num_envs, num_workers=args.num_workers, env_kwargs={"max_pieces": 260, "agent_pps": 3.5}
    )

    per_off, per_on = [], []
    try:
        for gkey, slabel, cp in targets:
            need_off = (gkey, slabel) not in cached_off
            need_ts = [t for t in args.temps if (gkey, slabel, float(t)) not in cached_on]
            model = load_model(str(cp), device=device) if (need_off or need_ts) else None

            if need_off:
                ph = evaluate_model_4phase(model, test_loader, phase_masks, device, ref_model=ref_bc_v3, expected_targets=None)
                sc = eval_offline_safe_crisis_kl(model, ref_bc_v3, test_loader, device)
                rec_off = {
                    "group": gkey, "seed": slabel, "ckpt": str(cp),
                    "test_top1": ph["all"]["top1"], "test_top3": ph["all"]["top3"], "test_nll": ph["all"]["nll"],
                    "opener_top1": ph["opener"]["top1"], "opener_nll": ph["opener"]["nll"],
                    "clean_mid_top1": ph["clean_mid"]["top1"], "clean_mid_nll": ph["clean_mid"]["nll"],
                    "skirmish_top1": ph["garbage_skirmish"]["top1"], "skirmish_nll": ph["garbage_skirmish"]["nll"],
                    "crisis_top1": ph["crisis"]["top1"], "crisis_nll": ph["crisis"]["nll"],
                    **sc,
                }
                print(
                    f"[Off] {gkey:28s} {slabel:8s} | All={rec_off['test_top1']*100:5.2f}% ({rec_off['test_nll']:.4f}) "
                    f"| Open={rec_off['opener_top1']*100:5.2f}% GbSkrm={rec_off['skirmish_top1']*100:5.2f}% "
                    f"| KL s/c={sc['kl_safe']:.4f}/{sc['kl_crisis']:.4f} ({sc['kl_selectivity']:.2f}x)",
                    flush=True,
                )
            else:
                rec_off = cached_off[(gkey, slabel)]
            per_off.append(rec_off)

            for temp in args.temps:
                if (gkey, slabel, float(temp)) in cached_on:
                    per_on.append(cached_on[(gkey, slabel, float(temp))])
                    continue
                t0 = time.perf_counter()
                on_m, episodes = eval_online_xplus_suite(
                    model, opp_models, vec, device, match_specs, agent_temp=temp, opp_temps=opp_temps
                )
                ai_xp = aggregate_episode_xplus_style(episodes)
                xp_div = compute_xplus_divergence(ai_xp, ref_all)
                turing = compute_turing_suite(ai_xp["round_xplus_vectors"], ref_all["round_xplus_vectors"])
                rec_on = {
                    "group": gkey, "seed": slabel, "temp": temp,
                    **on_m, **xp_div, **turing,
                    "tank_dig_rate": float(ai_xp.get("tank_dig_rate", 0.0)),
                    "eval_sec": round(time.perf_counter() - t0, 1),
                }
                per_on.append(rec_on)
                print(
                    f"  [T={temp:3.1f}] {gkey:28s} {slabel:8s} ({rec_on['eval_sec']:4.1f}s) | "
                    f"WR={rec_on['win_rate']*100:5.1f}% (vsBC3={rec_on['wr_vs_bc']*100:5.1f}% vsV29={rec_on['wr_vs_v29']*100:5.1f}%) "
                    f"| APP={rec_on['mean_app']:.3f} | JS_x+={rec_on['js_xplus_mean']:.4f} "
                    f"| Turing LR/RF/GB={rec_on['turing_lr']*100:4.1f}/{rec_on['turing_rf']*100:4.1f}/{rec_on['turing_gb']*100:4.1f}% "
                    f"| B2Bret={rec_on['b2b_retention_ai']*100:4.1f}% Surge={rec_on['surge_size_ai']:.1f} B4={rec_on['burst4_max_ai']:.1f}",
                    flush=True,
                )
    finally:
        vec.close()

    # Aggregate across seeds
    off_keys = [
        "test_top1", "test_top3", "test_nll", "opener_top1", "opener_nll",
        "clean_mid_top1", "skirmish_top1", "skirmish_nll", "crisis_top1",
        "kl_safe", "kl_crisis", "kl_selectivity",
    ]
    grouped_off = {}
    for gkey in dict.fromkeys(r["group"] for r in per_off):
        runs = [r for r in per_off if r["group"] == gkey]
        entry = {"n_seeds": len(runs)}
        for mk in off_keys:
            m, s, c = ci95_t([r[mk] for r in runs])
            entry[mk] = {"mean": m, "std": s, "ci95": c}
        grouped_off[gkey] = entry

    on_keys = [
        "win_rate", "wr_vs_bc", "wr_vs_v29", "wr_vs_spike", "wr_vs_downstack",
        "mean_apm", "mean_app", "mean_height", "pct_h_ge14", "mean_holes", "tank_dig_rate",
        "js_xplus_mean", "js_clear", "js_opener35", "js_surge_profile", "js_burst4", "js_skirmish", "js_well_ref",
        "turing_lr", "turing_rf", "turing_gb", "turing_mean",
        "b2b_retention_ai", "surge_own_h_ai", "surge_opp_h_ai", "surge_size_ai",
        "burst4_max_ai", "surge_win_extra_ai", "skirmish_cancel_ai", "skirmish_cblock_ai", "skirmish_tank_ai",
    ]
    grouped_on: Dict[str, Dict[str, dict]] = {}
    for gkey in dict.fromkeys(r["group"] for r in per_on):
        grouped_on[gkey] = {}
        for temp in args.temps:
            runs = [r for r in per_on if r["group"] == gkey and r["temp"] == temp]
            entry = {"n_seeds": len(runs)}
            for mk in on_keys:
                m, s, c = ci95_t([r.get(mk, float("nan")) for r in runs])
                if len(runs) == 1 and mk == "win_rate":
                    c = runs[0]["win_rate_ci95"]
                entry[mk] = {"mean": m, "std": s, "ci95": c}
            grouped_on[gkey][f"{temp:g}"] = entry

    payload = {
        "config": vars(args),
        "ref_5han": {k: v for k, v in ref_all.items() if not isinstance(v, np.ndarray)},
        "human_floor": human_floor,
        "per_run_offline": per_off,
        "per_run_online": per_on,
        "grouped_offline": grouped_off,
        "grouped_online": grouped_on,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown master tables
    md = [
        "# v3 Season 2 X+ Evaluation Summary (Greedy T=0.0 Main)",
        "",
        f"Strong X+ 192-match suite (`3.5 PPS`, Official RAW APM/APP): 64 vs `Stage 2 BC v3 (T=0.20)`, 64 vs `v29 (T=0.30)`, 32 vs `Spike (4.8 PPS)`, 32 vs `Downstack (4.8 PPS)`.",
        f"Real 5han Human-vs-Human Floor (85m vs 8m): `JS_xplus = {human_floor['js_xplus_mean']:.4f}` | Turing `LR={human_floor['turing_lr']*100:.1f}%`, `RF={human_floor['turing_rf']*100:.1f}%`, `GB={human_floor['turing_gb']*100:.1f}%`, `Mean={human_floor['turing_mean']*100:.1f}%`.",
        "",
        "## 1. Held-Out 5han Test 4-Phase Fidelity & Safe-vs-Crisis KL Selectivity",
        "",
        "| Model | Seeds | All Top-1 (%) | All NLL | Opener `<35` (%) | Gb Skirmish (%) | Crisis (%) | `KL_safe` | `KL_crisis` | Selectivity |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, e in grouped_off.items():
        top1_s = f"**{e['test_top1']['mean']*100:.2f} ± {e['test_top1']['ci95']*100:.2f}**" if e["n_seeds"] > 1 else f"**{e['test_top1']['mean']*100:.2f}**"
        sel_s = f"**{e['kl_selectivity']['mean']:.2f} ± {e['kl_selectivity']['ci95']:.2f}x**" if e["n_seeds"] > 1 else f"**{e['kl_selectivity']['mean']:.2f}x**"
        md.append(
            f"| `{gkey}` | {e['n_seeds']} | {top1_s} | {e['test_nll']['mean']:.4f} | "
            f"{e['opener_top1']['mean']*100:.2f} | **{e['skirmish_top1']['mean']*100:.2f}** | "
            f"{e['crisis_top1']['mean']*100:.2f} | {e['kl_safe']['mean']:.4f} | "
            f"{e['kl_crisis']['mean']:.4f} | {sel_s} |"
        )

    for temp in args.temps:
        tk = f"{temp:g}"
        tlbl = "Greedy (T=0.0)" if temp == 0 else f"T={tk}"
        md.extend([
            "",
            f"## 2. X+ 1v1 Performance & Nonlinear Turing Suite ({tlbl})",
            "",
            f"| Model | Seeds | Win Rate (%) | vs {args.bc_label} (%) | vs v29 (%) | RAW APP (APM) | `JS_xplus` (↓) | `JS_well` (ref) | Turing LR / RF / GB (%) | Turing Mean (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for gkey, by_t in grouped_on.items():
            e = by_t[tk]
            js_s = f"**{e['js_xplus_mean']['mean']:.4f} ± {e['js_xplus_mean']['ci95']:.4f}**" if e["n_seeds"] > 1 else f"**{e['js_xplus_mean']['mean']:.4f}**"
            tm_s = f"**{e['turing_mean']['mean']*100:.1f} ± {e['turing_mean']['ci95']*100:.1f}**" if e["n_seeds"] > 1 else f"**{e['turing_mean']['mean']*100:.1f}**"
            md.append(
                f"| `{gkey}` | {e['n_seeds']} | **{e['win_rate']['mean']*100:.1f} ± {e['win_rate']['ci95']*100:.1f}** | "
                f"{e['wr_vs_bc']['mean']*100:.1f} | {e['wr_vs_v29']['mean']*100:.1f} | "
                f"**{e['mean_app']['mean']:.3f}** ({e['mean_apm']['mean']:.1f}) | "
                f"{js_s} | {e['js_well_ref']['mean']:.4f} | "
                f"{e['turing_lr']['mean']*100:.1f} / {e['turing_rf']['mean']*100:.1f} / {e['turing_gb']['mean']*100:.1f} | "
                f"{tm_s} |"
            )

        md.extend([
            "",
            f"## 3. Season 2 X+ Tactical Style & Board Health ({tlbl}) vs. Real 5han",
            "",
            "| Model | B2B>=4 Ret (%) | Surge Own/Opp H | Surge Size | 4-pc Max Burst | ±3 Surge Extra | Inc>=4 Cancel / CBlock / Tank (%) | Mean H (`h>=14%`) | Holes | Dig<=3 (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Real 5han (Human)** | **{ref_all['b2b_retention_rate']*100:.1f}** | **{ref_all['surge_own_h_mean']:.1f} / {ref_all['surge_opp_h_mean']:.1f}** | **{ref_all['surge_size_mean']:.2f}** | **{ref_all['burst4_max_mean']:.1f}** | **{ref_all['surge_window_extra_mean']:.1f}** | **{ref_all['skirmish_cancel_rate']*100:.1f} / {ref_all['skirmish_cblock_rate']*100:.1f} / {ref_all['skirmish_tank_rate']*100:.1f}** | **9.36 (17.8%)** | **4.46** | **{ref_all.get('tank_dig_rate', 0.29)*100:.1f}** |",
        ])
        for gkey, by_t in grouped_on.items():
            e = by_t[tk]
            md.append(
                f"| `{gkey}` | {e['b2b_retention_ai']['mean']*100:.1f} | "
                f"{e['surge_own_h_ai']['mean']:.1f} / {e['surge_opp_h_ai']['mean']:.1f} | "
                f"{e['surge_size_ai']['mean']:.2f} | {e['burst4_max_ai']['mean']:.1f} | "
                f"{e['surge_win_extra_ai']['mean']:.1f} | "
                f"{e['skirmish_cancel_ai']['mean']*100:.1f} / {e['skirmish_cblock_ai']['mean']*100:.1f} / {e['skirmish_tank_ai']['mean']*100:.1f} | "
                f"{e['mean_height']['mean']:.2f} ({e['pct_h_ge14']['mean']*100:.1f}%) | "
                f"{e['mean_holes']['mean']:.2f} | {e['tank_dig_rate']['mean']*100:.1f} |"
            )

    (out_dir / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_v3_figures(grouped_on, grouped_off, ref_all, human_floor, out_dir / "figures", main_t=f"{args.temps[0]:g}", bc_label=args.bc_label)
    print(f"[v3 Eval] Saved master tables, JSON, and 4 figures -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
