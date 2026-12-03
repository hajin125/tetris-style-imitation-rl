"""Combine Greedy (T=0.0) main evaluation, T=1.0 comparison, and 4-phase diagnostic into results/v2_baseline/summary_table.md."""
import argparse
import json
from pathlib import Path


ORDER = [
    ("pure_bc_scratch", "Pure BC (scratch)"),
    ("stage1_base", "Stage 1 Pretrain (v29)"),
    ("stage2_bc", "Stage 2 BC v2 (93m)"),
    ("ppo_beta0", "Pure PPO (beta=0)"),
    ("ppo_beta0.02", "KL-PPO (beta=0.02)"),
    ("ppo_beta0.08", "KL-PPO (beta=0.08)"),
    ("ppo_beta0.25", "KL-PPO (beta=0.25)"),
    ("grpo_beta0.08", "KL-GRPO (beta=0.08)"),
]


def _fmt(entry: dict, scale: float = 1.0, dec: int = 1, n_seeds: int = 1, show_ci: bool = True) -> str:
    m = entry["mean"] * scale
    c = entry["ci95"] * scale
    if not show_ci or (n_seeds == 1 and c == 0.0):
        return f"{m:.{dec}f}"
    return f"{m:.{dec}f} ± {c:.{dec}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--greedy-json", default="results/v2_baseline/greedy_t0/eval_summary.json")
    p.add_argument("--stoch-json", default="results/v2_baseline/stochastic_t1/eval_summary.json")
    p.add_argument("--four-phase-json", default="results/v2_baseline/four_phase_diagnostic.json")
    p.add_argument("--output-md", default="results/v2_baseline/summary_table.md")
    args = p.parse_args()

    g_data = json.loads(Path(args.greedy_json).read_text(encoding="utf-8"))
    s_data = json.loads(Path(args.stoch_json).read_text(encoding="utf-8"))
    fp_data = json.loads(Path(args.four_phase_json).read_text(encoding="utf-8"))

    gg = g_data["grouped"]
    sg = s_data["grouped"]
    fg = fp_data["grouped"]

    lines = [
        "# v2 Baseline Evaluation Summary (93 Matches, Before v3 Upgrade)",
        "",
        "Fixed 192-match 1v1 test suite (`3.5 PPS`, Official TETR.IO RAW APM/APP). Multi-seed models report Mean ± 95% Student-t CI across seeds `42, 100, 2026`.",
        "",
        "## 1. Main Comparison: Greedy (`T=0.0`) vs. Stochastic (`T=1.0`)",
        "",
        "| Model | Seeds | Greedy (`T=0.0`) WR (%) | Greedy vs pi_BC (%) | Greedy RAW APP (APM) | Greedy `JS_core` (↓) | Greedy Turing (%) | `T=1.0` WR (%) | `T=1.0` RAW APP | `T=1.0` `JS_core` (↓) | Test Top-1 (%) | KL(pi‖pi_BC) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key, label in ORDER:
        if key not in gg or key not in sg:
            continue
        ge, se = gg[key], sg[key]
        ns = ge["n_seeds"]
        lines.append(
            f"| `{key}` | {ns} | **{_fmt(ge['win_rate'], 100, 1, ns)}** | "
            f"{(ge['wr_vs_bc']['mean'] if isinstance(ge['wr_vs_bc'], dict) else ge['wr_vs_bc'])*100:.1f} | "
            f"**{ge['mean_app']['mean']:.3f}** ({ge['mean_apm']['mean']:.1f}) | "
            f"{_fmt(ge['js_core_mean'], 1, 4, ns)} | "
            f"{_fmt(ge['turing_acc'], 100, 1, ns)} | "
            f"{_fmt(se['win_rate'], 100, 1, ns)} | "
            f"{se['mean_app']['mean']:.3f} | "
            f"{_fmt(se['js_core_mean'], 1, 4, ns)} | "
            f"{_fmt(ge['test_top1'], 100, 2, ns)} | "
            f"{_fmt(ge['test_kl_bc'], 1, 4, ns)} |"
        )

    lines.extend([
        "",
        "## 2. Held-Out 5han Test 4-Phase Diagnostic (N=5,011 verified decisions)",
        "",
        "| Model | Seeds | Overall Top-1 / NLL | Opener `<35` Top-1 / NLL | Clean Mid Top-1 / NLL | Garbage Skirmish Top-1 / NLL | Crisis (`h>=10 or inc>=4`) Top-1 / NLL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for key, _ in ORDER:
        if key not in fg:
            continue
        fe = fg[key]
        ns = fe["n_seeds"]
        ph = fe["phases"]
        def cell(pk):
            return f"{ph[pk]['top1']['mean']*100:.2f}% / {ph[pk]['nll']['mean']:.4f}"
        lines.append(
            f"| `{key}` | {ns} | {cell('all')} | {cell('opener')} | {cell('clean_mid')} | {cell('garbage_skirmish')} | {cell('crisis')} |"
        )

    out_p = Path(args.output_md)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[v2 Baseline Report] Wrote combined summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
