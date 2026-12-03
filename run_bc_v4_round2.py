"""Round 2 BC v4+ Breakthrough: Sharp Slow-LR + Spin-Aux Calibration + Deeper 3-Layer Set-Transformer
+ Multi-Family 5-Teacher Ensemble Distillation -> Single Fast Champion Student.

Runs cleanly on top of Round 1 checkpoints in runs/stage2_bc_v4/ and updates results/bc_v4/.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from run_bc_v4_experiments import run_step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", default="runs/stage2_bc_v4")
    p.add_argument("--results-dir", default="results/bc_v4")
    p.add_argument("--v29-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--bc2-ckpt", default="runs/stage2_bc_expanded/best.pt")
    p.add_argument("--bc3-ckpt", default="runs/stage2_bc_v3/best.pt")
    args = p.parse_args()

    py = sys.executable
    root = Path(args.output_root)
    res_dir = Path(args.results_dir)
    t_all = time.perf_counter()

    d1 = root / "bc_v4_hybrid_5han"
    d2_pre = root / "stage1_hybrid_opp232k"
    d2 = root / "bc_v4_hybrid_opp232k"
    d4 = root / "bc_v4_hybrid_opp232k_s100"
    d5_r1 = root / "bc_v4_distilled"

    # R2-1: Sharp 5-epoch slow-LR + Spin-Aux + higher reg from Stage 1 opp232k (fixes Ep 2 overshoot + spin drop!)
    d_slow = root / "bc_v4_slowlr_spin"
    run_step(
        "[R2-1/4] bc_v4_slowlr_spin (5ep sharp cosine lr=4.5e-5 + spin_aux=0.12)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d2_pre / "best.pt"),
            "--output-dir", str(d_slow),
            "--epochs", "5", "--batch-size", "64",
            "--lr", "4.5e-5",
            "--dropout", "0.18", "--weight-decay", "3e-2", "--ema-decay", "0.995",
            "--opener-alpha", "1.1", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.18", "--spin-aux-weight", "0.12", "--value-aux-weight", "0.05",
            "--kl-ref-ckpt", str(d2_pre / "best.pt"), "--kl-start", "0.025", "--kl-end", "0.005",
            "--patience", "5", "--seed", "777",
        ],
        d_slow / "train.log",
        skip_if=d_slow / "metrics.json",
    )

    # R2-2a: Independent Deeper 3-Layer Set-Transformer (v29-rooted!) Stage 1 on 232k X+ moves
    d_deep_pre = root / "stage1_deep3_opp232k"
    run_step(
        "[R2-2a/4] stage1_deep3_opp232k (v29 -> 3-layer d=192 Set-Transformer on 232k X+)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", args.v29_ckpt,
            "--after-dim", "128", "--set-d-model", "192", "--set-layers", "3", "--set-heads", "4",
            "--include-train-opponents",
            "--output-dir", str(d_deep_pre),
            "--warmup-new-epochs", "2", "--warmup-lr", "9e-4",
            "--epochs", "6", "--batch-size", "128",
            "--lr", "2.0e-4", "--new-lr", "5e-4",
            "--dropout", "0.15", "--label-smoothing", "0.01", "--weight-decay", "2e-2", "--ema-decay", "0.998",
            "--opener-alpha", "0.0", "--skirmish-weight", "1.0",
            "--hold-aux-weight", "0.15", "--spin-aux-weight", "0.12", "--value-aux-weight", "0.05",
            "--patience", "4", "--seed", "2026",
        ],
        d_deep_pre / "train.log",
        skip_if=d_deep_pre / "metrics.json",
    )

    # R2-2b: Stage 2 5han Specialization of Deep3 (sharp 5-epoch slow-LR + Spin-Aux!)
    d_deep = root / "bc_v4_deep3_opp232k"
    run_step(
        "[R2-2b/4] bc_v4_deep3_opp232k (Deep3 5ep sharp slow-LR 5han specialization)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d_deep_pre / "best.pt"),
            "--output-dir", str(d_deep),
            "--epochs", "5", "--batch-size", "64",
            "--lr", "5e-5",
            "--dropout", "0.18", "--weight-decay", "3e-2", "--ema-decay", "0.995",
            "--opener-alpha", "1.1", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.18", "--spin-aux-weight", "0.12", "--value-aux-weight", "0.05",
            "--kl-ref-ckpt", str(d_deep_pre / "best.pt"), "--kl-start", "0.025", "--kl-end", "0.005",
            "--patience", "5", "--seed", "2026",
        ],
        d_deep / "train.log",
        skip_if=d_deep / "metrics.json",
    )

    # R2-3: Multi-Family ALL-69-70%-Class 5-Teacher Ensemble Distillation -> Single Fast Student!
    teachers_5 = [
        str(d2 / "best.pt"),       # hybrid opp232k s42 (74.5% WR, JS 0.0179)
        str(d_slow / "best.pt"),   # slow-LR + spin_aux
        str(d_deep / "best.pt"),   # independent 3-layer d=192 + after_dim=128 + spin_aux
        str(d1 / "best.pt"),       # direct v29 -> 5han trajectory (Turing 72.9%)
        args.bc3_ckpt,             # pure Spatial v4 architecture (zero afterstate -> high diversity!)
    ]
    d_pro = root / "bc_v4_pro_distilled"
    run_step(
        "[R2-3/4] bc_v4_pro_distilled (5-Teacher Multi-Family Ensemble KD -> Single Fast Student)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d2_pre / "best.pt"),
            "--teacher-ckpts", *teachers_5,
            "--kd-alpha", "0.45", "--kd-temp", "1.5",
            "--output-dir", str(d_pro),
            "--epochs", "6", "--batch-size", "64",
            "--lr", "7e-5",
            "--dropout", "0.14", "--weight-decay", "2e-2", "--ema-decay", "0.996",
            "--opener-alpha", "1.1", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.15", "--spin-aux-weight", "0.10", "--value-aux-weight", "0.05",
            "--patience", "6", "--seed", "42",
        ],
        d_pro / "train.log",
        skip_if=d_pro / "metrics.json",
    )

    # R2-4: Final Comprehensive Master Evaluation -> results/bc_v4
    eval_models = [
        f"stage1_v29={args.v29_ckpt}",
        f"stage2_bc_v2={args.bc2_ckpt}",
        f"stage2_bc_v3={args.bc3_ckpt}",
        f"bc_v4_hybrid_5han={d1 / 'best.pt'}",
        f"bc_v4_hybrid_opp232k={d2 / 'best.pt'}",
        f"bc_v4_slowlr_spin={d_slow / 'best.pt'}",
        f"bc_v4_deep3_opp232k={d_deep / 'best.pt'}",
        f"bc_v4_distilled_r1={d5_r1 / 'best.pt'}",
        f"bc_v4_pro_distilled={d_pro / 'best.pt'}",
    ]
    run_step(
        "[R2-4/4] Final Master BC v4+ Imitation Evaluation -> results/bc_v4",
        [
            py, "-u", "-m", "rl_eval.evaluate_bc_v4",
            "--models", *eval_models,
            "--ensemble-members", *teachers_5,
            "--ensemble-name", "bc_v4_ensemble_5m",
            "--opp-bc-ckpt", args.bc3_ckpt,
            "--base-ckpt", args.v29_ckpt,
            "--temps", "0.0", "1.0",
            "--matches", "192",
            "--output-dir", str(res_dir),
        ],
        res_dir / "eval_r2.log",
    )

    # Promote best SINGLE fast BC v4 model to runs/stage2_bc_v4/best.pt
    eval_data = json.loads((res_dir / "eval_bc_v4.json").read_text(encoding="utf-8"))
    single_cands = [r for r in eval_data["offline"] if r["name"].startswith("bc_v4_") and "ensemble" not in r["name"]]
    best_single = max(single_cands, key=lambda r: (r["top1"] - 0.15 * r["nll"]))
    shutil.copy2(Path(best_single["ckpt"]), root / "best.pt")
    print(
        f"\n[PROMOTED CHAMPION] -> {root / 'best.pt'} ({best_single['name']}: "
        f"Test Top-1={best_single['top1']*100:.2f}%, NLL={best_single['nll']:.4f}, "
        f"Hold={best_single['hold_acc']*100:.2f}%, Spin={best_single['spin_acc']*100:.2f}%)",
        flush=True,
    )
    print(f"[BC v4 ROUND 2 ALL DONE] Total wall time: {(time.perf_counter()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
