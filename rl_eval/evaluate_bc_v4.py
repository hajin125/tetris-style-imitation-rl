"""Master BC v4 Imitation Quality Evaluation Suite.

Evaluates the full BC progression from Stage 1 v29 -> Stage 2 BC v2 -> Stage 2 BC v3 ->
Stage 2 BC v4 (SpatialAfterstateV5 ablations, 232k X+ opponent pretraining, wider 64x6 backbone,
Multi-Model Teacher Ensemble, and Distilled Single Student) on BOTH:
  1. Offline Held-Out 5han Test (N=5,011): Top-1/2/3/5, NLL, 4-Phase breakdown, Hold Acc, Spin Acc.
  2. Live 1v1 Strong X+ Suite (192 matches, Greedy T=0.0 main + T=1.0): Win Rate, RAW APP/APM,
     JS_xplus, Nonlinear Turing (LR/RF/GB vs 5han Human Floor), B2B>=4 Ret, Surge, 4-pc Burst.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from finetune_bc_v4 import evaluate_bc_detailed
from inference import load_model
from rl_env.vec_env import AsyncVec1v1Env
from rl_eval.diagnose_4phase import build_or_load_test_phase_meta, build_phase_masks, evaluate_model_4phase
from rl_eval.evaluate_v3 import build_xplus_test_specs, eval_online_xplus_suite
from rl_eval.style_metrics import (
    aggregate_episode_xplus_style,
    compute_turing_suite,
    compute_xplus_divergence,
    extract_5han_xplus_reference,
)
from split_protocol import read_split_reference
from v4_features import CachedReplayDatasetV4, collate_v4_batch, split_v4_with_reference


class LogitEnsemblePolicy(nn.Module):
    """Equal-weighted (or custom-weighted) logit average across diverse BC models."""

    feature_schema = 4

    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        if weights is None:
            w = [1.0 / len(models)] * len(models)
        else:
            s = sum(weights)
            w = [x / s for x in weights]
        self.weights = w

    def forward(self, **batch):
        logits = None
        for m, w in zip(self.models, self.weights):
            out = m(**batch)["logits"]
            logits = out * w if logits is None else (logits + out * w)
        return {"logits": logits}


def plot_bc_v4_figures(off_rows: List[dict], on_by_t: Dict[str, List[dict]], ref_all: dict, human_floor: dict, fig_dir: Path, main_t: str = "0"):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.0, "axes.grid": True, "grid.alpha": 0.3})

    labels = [r["name"] for r in off_rows]
    x = np.arange(len(labels))
    cmap = plt.get_cmap("tab10")
    cols = [cmap(i % 10) for i in range(len(labels))]

    # 1. Offline 4-Phase + Hold Accuracy + NLL progression
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    w = 0.20
    axes[0].bar(x - 1.5 * w, [r["top1"] * 100 for r in off_rows], w, label="All Top-1", color="#1f77b4")
    axes[0].bar(x - 0.5 * w, [r["opener_top1"] * 100 for r in off_rows], w, label="Opener (<35)", color="#ff7f0e")
    axes[0].bar(x + 0.5 * w, [r["skirmish_top1"] * 100 for r in off_rows], w, label="Gb Skirmish", color="#2ca02c")
    axes[0].bar(x + 1.5 * w, [r["crisis_top1"] * 100 for r in off_rows], w, label="Crisis", color="#d62728")
    axes[0].set_ylim(55, max(78, max(r["opener_top1"] * 100 for r in off_rows) + 3))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    axes[0].set_ylabel("Held-Out 5han Top-1 Accuracy (%)")
    axes[0].set_title("4-Phase Held-Out 5han Fidelity (N=5,011)")
    axes[0].legend(fontsize=7.8)

    axes[1].bar(x - 0.18, [r["hold_acc"] * 100 for r in off_rows], 0.35, label="Hold Decision Acc", color="#9467bd")
    axes[1].bar(x + 0.18, [r["spin_acc"] * 100 for r in off_rows], 0.35, label="T-Spin / Spin Acc", color="#17becf")
    axes[1].set_ylim(70, 96)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Hold Decision & Spin Imitation Accuracy")
    axes[1].legend(fontsize=8.0)

    axes[2].bar(x, [r["nll"] for r in off_rows], 0.55, color=cols, alpha=0.88)
    for xi, r in enumerate(off_rows):
        axes[2].text(xi, r["nll"] + 0.008, f"{r['nll']:.3f}", ha="center", fontsize=7.6, fontweight="bold")
    axes[2].set_ylim(min(r["nll"] for r in off_rows) - 0.08, max(r["nll"] for r in off_rows) + 0.08)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    axes[2].set_ylabel("Held-Out Test NLL (Lower = Better)")
    axes[2].set_title("Calibration & Likelihood Progression (NLL)")
    fig.tight_layout()
    fig.savefig(fig_dir / "bc_v4_offline_4phase.png", dpi=180)
    plt.close(fig)

    rows_on = on_by_t.get(main_t, [])
    if not rows_on:
        return

    # 2. Live 1v1 X+ Win Rate vs JS_xplus & Nonlinear Turing Mean
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    for i, r in enumerate(rows_on):
        mk = "*" if ("v4_" in r["name"] or "ensemble" in r["name"]) else "D"
        ms = 13 if mk == "*" else 8
        axes[0].errorbar(
            r["js_xplus_mean"], r["win_rate"] * 100, yerr=r["win_rate_ci95"] * 100,
            fmt=mk, color=cmap(i % 10), markersize=ms, capsize=4, label=r["name"],
        )
        axes[1].errorbar(
            r["turing_mean"] * 100, r["win_rate"] * 100, yerr=r["win_rate_ci95"] * 100,
            fmt=mk, color=cmap(i % 10), markersize=ms, capsize=4, label=r["name"],
        )
    axes[0].axvline(human_floor["js_xplus_mean"], color="#111111", linestyle="--", label=f"5han Floor ({human_floor['js_xplus_mean']:.4f})")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Season 2 X+ Style JS Divergence (Right = Closer to 5han)")
    axes[0].set_ylabel(f"X+ 1v1 Win Rate (%) [T={main_t}]")
    axes[0].set_title("Pure BC Progression: Win Rate vs. X+ Style Fidelity")
    axes[0].legend(fontsize=7.6, loc="lower left")

    axes[1].axvline(human_floor["turing_mean"] * 100, color="#111111", linestyle="--", label=f"5han Floor ({human_floor['turing_mean']*100:.1f}%)")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Nonlinear Turing Mean Acc LR/RF/GB (%) [50%=Indistinguishable]")
    axes[1].set_ylabel(f"X+ 1v1 Win Rate (%) [T={main_t}]")
    axes[1].set_title("Pure BC Progression: Win Rate vs. Nonlinear Turing Test")
    axes[1].legend(fontsize=7.6, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "bc_v4_online_imitation.png", dpi=180)
    plt.close(fig)

    # 3. Season 2 X+ Tactical Similarity to Real 5han (APP, B2B Ret, Surge Size, 4-pc Burst)
    on_labels = [r["name"] for r in rows_on]
    xo = np.arange(len(on_labels))
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.5))
    specs = [
        ("mean_app", "Official RAW APP", 1.0, ref_all["mean_app"]),
        ("b2b_retention_ai", "B2B>=4 Retention (%)", 100.0, ref_all["b2b_retention_rate"] * 100.0),
        ("surge_size_ai", "Mean Surge Size", 1.0, ref_all["surge_size_mean"]),
        ("burst4_max_ai", "4-Piece Max Burst", 1.0, ref_all["burst4_max_mean"]),
    ]
    for ax, (mk, title, sc, ref_v) in zip(axes, specs):
        vals = [r[mk] * sc for r in rows_on]
        ax.bar(xo, vals, color=[cmap(i % 10) for i in range(len(on_labels))], alpha=0.88)
        ax.axhline(ref_v, color="#111111", linestyle="--", linewidth=1.6, label=f"Real 5han ({ref_v:.2f})")
        ax.set_xticks(xo)
        ax.set_xticklabels(on_labels, rotation=32, ha="right", fontsize=7.6)
        ax.set_title(title)
        ax.legend(fontsize=7.6)
    fig.tight_layout()
    fig.savefig(fig_dir / "bc_v4_tactical_vs_5han.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True, help="List of name=ckpt_path pairs")
    p.add_argument("--ensemble-members", nargs="*", default=None, help="Checkpoint paths to combine as Teacher Ensemble")
    p.add_argument("--ensemble-name", default="bc_v4_ensemble")
    p.add_argument("--opp-bc-ckpt", default="runs/stage2_bc_v3/best.pt")
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--temps", type=float, nargs="+", default=[0.0, 1.0])
    p.add_argument("--matches", type=int, default=192)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--output-dir", default="results/bc_v4")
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

    paths = sorted(Path(args.data_dir).glob("*.ttrm"))
    ds_meta = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=True)
    ds_clean = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=False)
    indices, _ = split_v4_with_reference(ds_meta, ref_split)
    test_loader_meta = DataLoader(Subset(ds_meta, indices["test"]), batch_size=96, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)
    test_loader_clean = DataLoader(Subset(ds_clean, indices["test"]), batch_size=96, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)
    phase_meta = build_or_load_test_phase_meta(args.data_dir, args.split_ref)
    phase_masks = build_phase_masks(phase_meta)

    opp_bc = load_model(args.opp_bc_ckpt, device=device)
    base_v29 = load_model(args.base_ckpt, device=device)
    opp_models = {"stage2_bc": opp_bc, "base_bc": base_v29}
    opp_temps = {"stage2_bc": 0.20, "base_bc": 0.30}
    match_specs = build_xplus_test_specs(args.matches, base_seed=800000)

    eval_specs: List[Tuple[str, object]] = []
    for item in args.models:
        name, ckpt_path = item.split("=", 1)
        if Path(ckpt_path).exists():
            eval_specs.append((name, ckpt_path))
    if args.ensemble_members:
        valid_ens = [c for c in args.ensemble_members if Path(c).exists()]
        if len(valid_ens) >= 2:
            eval_specs.append((args.ensemble_name, valid_ens))

    off_rows: List[dict] = []
    on_by_t: Dict[str, List[dict]] = {f"{t:g}": [] for t in args.temps}

    vec = AsyncVec1v1Env(num_envs=args.num_envs, num_workers=args.num_workers, env_kwargs={"max_pieces": 260, "agent_pps": 3.5})
    try:
        for name, spec in eval_specs:
            if isinstance(spec, list):
                model = LogitEnsemblePolicy([load_model(c, device=device) for c in spec]).to(device).eval()
                ckpt_desc = "+".join(spec)
            else:
                model = load_model(spec, device=device)
                ckpt_desc = str(spec)

            det = evaluate_bc_detailed(model, test_loader_meta, device)
            ph = evaluate_model_4phase(model, test_loader_clean, phase_masks, device, ref_model=None, expected_targets=None)
            rec_off = {
                "name": name,
                "ckpt": ckpt_desc,
                **det,
                "opener_top1": ph["opener"]["top1"], "opener_nll": ph["opener"]["nll"],
                "clean_mid_top1": ph["clean_mid"]["top1"], "clean_mid_nll": ph["clean_mid"]["nll"],
                "skirmish_top1": ph["garbage_skirmish"]["top1"], "skirmish_nll": ph["garbage_skirmish"]["nll"],
                "crisis_top1": ph["crisis"]["top1"], "crisis_nll": ph["crisis"]["nll"],
            }
            off_rows.append(rec_off)
            print(
                f"[Off] {name:26s} | Top1={det['top1']*100:5.2f}% Top2={det['top2']*100:5.2f}% Top3={det['top3']*100:5.2f}% "
                f"NLL={det['nll']:.4f} | Hold={det['hold_acc']*100:5.2f}% Spin={det['spin_acc']*100:5.2f}% "
                f"| Open={rec_off['opener_top1']*100:5.2f}% Skrm={rec_off['skirmish_top1']*100:5.2f}% Cris={rec_off['crisis_top1']*100:5.2f}%",
                flush=True,
            )

            for temp in args.temps:
                t0 = time.perf_counter()
                on_m, episodes = eval_online_xplus_suite(
                    model, opp_models, vec, device, match_specs, agent_temp=temp, opp_temps=opp_temps
                )
                ai_xp = aggregate_episode_xplus_style(episodes)
                xp_div = compute_xplus_divergence(ai_xp, ref_all)
                turing = compute_turing_suite(ai_xp["round_xplus_vectors"], ref_all["round_xplus_vectors"])
                rec_on = {
                    "name": name, "temp": temp,
                    **on_m, **xp_div, **turing,
                    "eval_sec": round(time.perf_counter() - t0, 1),
                }
                on_by_t[f"{temp:g}"].append(rec_on)
                print(
                    f"  [T={temp:3.1f}] {name:26s} ({rec_on['eval_sec']:4.1f}s) | "
                    f"WR={rec_on['win_rate']*100:5.1f}% (vsBC3={rec_on['wr_vs_bc']*100:5.1f}% vsV29={rec_on['wr_vs_v29']*100:5.1f}%) "
                    f"| APP={rec_on['mean_app']:.3f} ({rec_on['mean_apm']:.1f}) | JS_x+={rec_on['js_xplus_mean']:.4f} "
                    f"| Turing LR/RF/GB={rec_on['turing_lr']*100:4.1f}/{rec_on['turing_rf']*100:4.1f}/{rec_on['turing_gb']*100:4.1f}% (Mean={rec_on['turing_mean']*100:4.1f}%) "
                    f"| B2Bret={rec_on['b2b_retention_ai']*100:4.1f}% Surge={rec_on['surge_size_ai']:.2f} B4={rec_on['burst4_max_ai']:.1f}",
                    flush=True,
                )
    finally:
        vec.close()

    payload = {
        "ref_5han": {k: v for k, v in ref_all.items() if not isinstance(v, np.ndarray)},
        "human_floor": human_floor,
        "offline": off_rows,
        "online_by_temp": on_by_t,
    }
    (out_dir / "eval_bc_v4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        "# Stage 2 BC v4 Pure Imitation Quality Report (Greedy T=0.0 Main)",
        "",
        f"Held-Out 5han Test (`N=5,011`, exact locked split) + 192-match Strong X+ Live 1v1 Suite (`3.5 PPS`, Official RAW APM/APP).",
        f"Real 5han Human-vs-Human Floor (85m vs 8m): `JS_xplus = {human_floor['js_xplus_mean']:.4f}` | Turing `LR={human_floor['turing_lr']*100:.1f}%`, `RF={human_floor['turing_rf']*100:.1f}%`, `GB={human_floor['turing_gb']*100:.1f}%`, `Mean={human_floor['turing_mean']*100:.1f}%`.",
        "",
        "## 1. Offline Held-Out 5han Fidelity (4-Phase + Hold & Spin Accuracy)",
        "",
        "| Model | Top-1 (%) | Top-2 (%) | Top-3 (%) | NLL (↓) | Hold Acc (%) | Spin Acc (%) | Opener `<35` (%) | Clean Mid (%) | Gb Skirmish (%) | Crisis (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in off_rows:
        md.append(
            f"| `{r['name']}` | **{r['top1']*100:.2f}** | {r['top2']*100:.2f} | {r['top3']*100:.2f} | "
            f"**{r['nll']:.4f}** | **{r['hold_acc']*100:.2f}** | {r['spin_acc']*100:.2f} | "
            f"{r['opener_top1']*100:.2f} | {r['clean_mid_top1']*100:.2f} | **{r['skirmish_top1']*100:.2f}** | {r['crisis_top1']*100:.2f} |"
        )

    for temp in args.temps:
        tk = f"{temp:g}"
        tlbl = "Greedy (T=0.0)" if temp == 0 else f"T={tk}"
        md.extend([
            "",
            f"## 2. Live 1v1 X+ Performance & Nonlinear Turing Suite ({tlbl})",
            "",
            "| Model | Win Rate (%) | vs BCv3 (%) | vs v29 (%) | RAW APP (APM) | `JS_xplus` (↓) | `JS_well` (ref) | Turing LR / RF / GB (%) | Turing Mean (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in on_by_t[tk]:
            md.append(
                f"| `{r['name']}` | **{r['win_rate']*100:.1f} ± {r['win_rate_ci95']*100:.1f}** | "
                f"{r['wr_vs_bc']*100:.1f} | {r['wr_vs_v29']*100:.1f} | "
                f"**{r['mean_app']:.3f}** ({r['mean_apm']:.1f}) | "
                f"**{r['js_xplus_mean']:.4f}** | {r['js_well_ref']:.4f} | "
                f"{r['turing_lr']*100:.1f} / {r['turing_rf']*100:.1f} / {r['turing_gb']*100:.1f} | "
                f"**{r['turing_mean']*100:.1f}** |"
            )

        md.extend([
            "",
            f"## 3. Season 2 X+ Tactical Style Profile ({tlbl}) vs. Real 5han",
            "",
            "| Model | B2B>=4 Ret (%) | Surge Own/Opp H | Surge Size | 4-pc Max Burst | ±3 Surge Extra | Inc>=4 Cancel / CBlock / Tank (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Real 5han (Human)** | **{ref_all['b2b_retention_rate']*100:.1f}** | **{ref_all['surge_own_h_mean']:.1f} / {ref_all['surge_opp_h_mean']:.1f}** | **{ref_all['surge_size_mean']:.2f}** | **{ref_all['burst4_max_mean']:.1f}** | **{ref_all['surge_window_extra_mean']:.1f}** | **{ref_all['skirmish_cancel_rate']*100:.1f} / {ref_all['skirmish_cblock_rate']*100:.1f} / {ref_all['skirmish_tank_rate']*100:.1f}** |",
        ])
        for r in on_by_t[tk]:
            md.append(
                f"| `{r['name']}` | {r['b2b_retention_ai']*100:.1f} | "
                f"{r['surge_own_h_ai']:.1f} / {r['surge_opp_h_ai']:.1f} | "
                f"{r['surge_size_ai']:.2f} | {r['burst4_max_ai']:.1f} | "
                f"{r['surge_win_extra_ai']:.1f} | "
                f"{r['skirmish_cancel_ai']*100:.1f} / {r['skirmish_cblock_ai']*100:.1f} / {r['skirmish_tank_ai']*100:.1f} |"
            )

    (out_dir / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_bc_v4_figures(off_rows, on_by_t, ref_all, human_floor, out_dir / "figures", main_t=f"{args.temps[0]:g}")
    print(f"[BC v4 Eval] Saved master report, JSON, and 3 figures -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
