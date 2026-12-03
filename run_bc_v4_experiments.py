"""Resumable overnight orchestrator for Stage 2 BC v4 Pure Imitation Breakthrough.

Runs cleanly separated experiments in runs/stage2_bc_v4/ and evaluates everything in results/bc_v4/:
  1. bc_v4_hybrid_5han       : v29 -> SpatialAfterstateV5 on 5han (isolates pure architecture + Hold-Aux + EMA gain)
  2. bc_v4_hybrid_opp232k    : v29 -> Stage 1 (232k train-only X+ moves) -> Stage 2 (5han specialization)
  3. bc_v4_wide_opp232k      : Scratch 64ch x 6blk SpatialAfterstateV5 -> Stage 1 (232k X+) -> Stage 2 (5han)
  4. bc_v4_hybrid_opp232k_s100: Seed-100 diverse Stage 2 specialization from Stage 1 opp232k
  5. bc_v4_distilled         : Single fast SpatialAfterstateV5 Student distilled from 3-model diverse Teacher Ensemble
  6. Master BC v4 Eval       : Offline 4-Phase + Hold/Spin Acc + 192-match X+ Live 1v1 + Nonlinear Turing (LR/RF/GB)
  7. Auto-promote best single checkpoint -> runs/stage2_bc_v4/best.pt + BC Evolution 1v1 GIF.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_step(label: str, cmd: list, log_path: Path, skip_if: Path = None):
    if skip_if is not None and skip_if.exists():
        print(f"[SKIP] {label} (already exists: {skip_if})", flush=True)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== START {label} ===", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if any(line.startswith(pfx) for pfx in ("[BC v4]", "[Epoch ", "[Warmup ", "  4-Phase", "[Off]", "  [T=")):
                print("  " + line.rstrip(), flush=True)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with rc={rc}; see {log_path}")
    print(f"=== DONE {label} in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)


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
    root.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # 1. Pure Architecture Ablation: v29 -> SpatialAfterstateV5 on 5han only
    d1 = root / "bc_v4_hybrid_5han"
    run_step(
        "[1/6] bc_v4_hybrid_5han (v29 -> v5_hybrid on 5han)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", args.v29_ckpt,
            "--output-dir", str(d1),
            "--warmup-new-epochs", "3", "--warmup-lr", "8e-4",
            "--epochs", "14", "--batch-size", "64",
            "--lr", "1.2e-4", "--new-lr", "4e-4",
            "--dropout", "0.12", "--weight-decay", "1.5e-2", "--ema-decay", "0.997",
            "--opener-alpha", "1.0", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.15", "--value-aux-weight", "0.05",
            "--kl-ref-ckpt", args.v29_ckpt, "--kl-start", "0.03", "--kl-end", "0.003",
            "--patience", "5", "--seed", "42",
        ],
        d1 / "train.log",
        skip_if=d1 / "metrics.json",
    )

    # 2a. Universal Season 2 X+ Pretrain (232k train-only moves: 5han + 85 opponents, 0 held-out leakage)
    d2_pre = root / "stage1_hybrid_opp232k"
    run_step(
        "[2a/6] stage1_hybrid_opp232k (v29 -> 232k X+ pretrain)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", args.v29_ckpt,
            "--include-train-opponents",
            "--output-dir", str(d2_pre),
            "--warmup-new-epochs", "2", "--warmup-lr", "1e-3",
            "--epochs", "8", "--batch-size", "128",
            "--lr", "2.5e-4", "--new-lr", "6e-4",
            "--dropout", "0.12", "--label-smoothing", "0.01", "--weight-decay", "1.5e-2", "--ema-decay", "0.998",
            "--opener-alpha", "0.0", "--skirmish-weight", "1.0",
            "--hold-aux-weight", "0.15", "--value-aux-weight", "0.05",
            "--patience", "4", "--seed", "42",
        ],
        d2_pre / "train.log",
        skip_if=d2_pre / "metrics.json",
    )

    # 2b. Stage 2 5han Specialization from 232k X+ pretrain
    d2 = root / "bc_v4_hybrid_opp232k"
    run_step(
        "[2b/6] bc_v4_hybrid_opp232k (Stage 2 5han specialization)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d2_pre / "best.pt"),
            "--output-dir", str(d2),
            "--epochs", "14", "--batch-size", "64",
            "--lr", "1.0e-4",
            "--dropout", "0.12", "--weight-decay", "1.5e-2", "--ema-decay", "0.997",
            "--opener-alpha", "1.0", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.15", "--value-aux-weight", "0.05",
            "--kl-ref-ckpt", str(d2_pre / "best.pt"), "--kl-start", "0.02", "--kl-end", "0.002",
            "--patience", "5", "--seed", "42",
        ],
        d2 / "train.log",
        skip_if=d2 / "metrics.json",
    )

    # 3a. Wider/Deeper Scratch Backbone (64ch x 6blk, ctx=192, hid=320) on 232k X+ moves
    d3_pre = root / "stage1_wide_opp232k"
    run_step(
        "[3a/6] stage1_wide_opp232k (64ch x 6blk scratch -> 232k X+ pretrain)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--from-scratch",
            "--channels", "64", "--blocks", "6", "--context-dim", "192", "--hidden-dim", "320",
            "--after-dim", "128", "--set-d-model", "192", "--set-layers", "2", "--set-heads", "4",
            "--include-train-opponents",
            "--output-dir", str(d3_pre),
            "--epochs", "14", "--batch-size", "128",
            "--lr", "5e-4",
            "--dropout", "0.15", "--label-smoothing", "0.01", "--weight-decay", "2e-2", "--ema-decay", "0.998",
            "--opener-alpha", "0.0", "--skirmish-weight", "1.0",
            "--hold-aux-weight", "0.15", "--value-aux-weight", "0.05",
            "--patience", "5", "--seed", "42",
        ],
        d3_pre / "train.log",
        skip_if=d3_pre / "metrics.json",
    )

    # 3b. Stage 2 5han Specialization of Wider/Deeper 64x6 Backbone
    d3 = root / "bc_v4_wide_opp232k"
    run_step(
        "[3b/6] bc_v4_wide_opp232k (64ch x 6blk Stage 2 5han specialization)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d3_pre / "best.pt"),
            "--output-dir", str(d3),
            "--epochs", "14", "--batch-size", "64",
            "--lr", "1.0e-4",
            "--dropout", "0.15", "--weight-decay", "2e-2", "--ema-decay", "0.997",
            "--opener-alpha", "1.0", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.15", "--value-aux-weight", "0.05",
            "--kl-ref-ckpt", str(d3_pre / "best.pt"), "--kl-start", "0.02", "--kl-end", "0.002",
            "--patience", "5", "--seed", "42",
        ],
        d3 / "train.log",
        skip_if=d3 / "metrics.json",
    )

    # 4. Seed-100 Diverse Hybrid Specialization (for richer Teacher Ensemble)
    d4 = root / "bc_v4_hybrid_opp232k_s100"
    run_step(
        "[4/6] bc_v4_hybrid_opp232k_s100 (seed=100 diverse 5han specialization)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d2_pre / "best.pt"),
            "--output-dir", str(d4),
            "--epochs", "14", "--batch-size", "64",
            "--lr", "1.1e-4",
            "--dropout", "0.12", "--weight-decay", "1.5e-2", "--ema-decay", "0.997",
            "--opener-alpha", "1.3", "--skirmish-weight", "1.6",
            "--hold-aux-weight", "0.18", "--value-aux-weight", "0.05",
            "--patience", "5", "--seed", "100",
        ],
        d4 / "train.log",
        skip_if=d4 / "metrics.json",
    )

    # 5. Multi-Architecture Teacher Ensemble Knowledge Distillation -> Single Fast Student
    teachers = [str(d2 / "best.pt"), str(d3 / "best.pt"), str(d1 / "best.pt"), str(d4 / "best.pt")]
    d5 = root / "bc_v4_distilled"
    run_step(
        "[5/6] bc_v4_distilled (4-Teacher Ensemble KD -> Single Fast Student)",
        [
            py, "-u", "finetune_bc_v4.py",
            "--init-from", str(d2_pre / "best.pt"),
            "--teacher-ckpts", *teachers,
            "--kd-alpha", "0.40", "--kd-temp", "1.4",
            "--output-dir", str(d5),
            "--epochs", "14", "--batch-size", "64",
            "--lr", "1.2e-4",
            "--dropout", "0.10", "--weight-decay", "1.5e-2", "--ema-decay", "0.997",
            "--opener-alpha", "1.0", "--skirmish-weight", "1.4",
            "--hold-aux-weight", "0.15", "--value-aux-weight", "0.05",
            "--patience", "5", "--seed", "2026",
        ],
        d5 / "train.log",
        skip_if=d5 / "metrics.json",
    )

    # 6. Master BC v4 Imitation Evaluation Suite (Offline 4-Phase + Hold/Spin + 192-match X+ Live 1v1 + Turing)
    eval_models = [
        f"stage1_v29={args.v29_ckpt}",
        f"stage2_bc_v2={args.bc2_ckpt}",
        f"stage2_bc_v3={args.bc3_ckpt}",
        f"bc_v4_hybrid_5han={d1 / 'best.pt'}",
        f"bc_v4_hybrid_opp232k={d2 / 'best.pt'}",
        f"bc_v4_wide_opp232k={d3 / 'best.pt'}",
        f"bc_v4_distilled={d5 / 'best.pt'}",
    ]
    run_step(
        "[6/6] Master BC v4 Imitation Evaluation -> results/bc_v4",
        [
            py, "-u", "-m", "rl_eval.evaluate_bc_v4",
            "--models", *eval_models,
            "--ensemble-members", str(d2 / "best.pt"), str(d3 / "best.pt"), str(d4 / "best.pt"),
            "--ensemble-name", "bc_v4_ensemble_3m",
            "--opp-bc-ckpt", args.bc3_ckpt,
            "--base-ckpt", args.v29_ckpt,
            "--temps", "0.0", "1.0",
            "--matches", "192",
            "--output-dir", str(res_dir),
        ],
        res_dir / "eval.log",
    )

    # Auto-promote best SINGLE fast BC v4 model to runs/stage2_bc_v4/best.pt based on combined Test NLL + Top-1
    eval_data = json.loads((res_dir / "eval_bc_v4.json").read_text(encoding="utf-8"))
    single_cands = [r for r in eval_data["offline"] if r["name"].startswith("bc_v4_") and "ensemble" not in r["name"]]
    best_single = max(single_cands, key=lambda r: (r["top1"] - 0.15 * r["nll"]))
    best_ckpt = Path(best_single["ckpt"])
    shutil.copy2(best_ckpt, root / "best.pt")
    print(
        f"\n[PROMOTED] Best single fast BC v4 model -> {root / 'best.pt'} "
        f"({best_single['name']}: Test Top-1={best_single['top1']*100:.2f}%, NLL={best_single['nll']:.4f}, Hold={best_single['hold_acc']*100:.2f}%)",
        flush=True,
    )
    print(f"[BC v4 ALL DONE] Total wall time: {(time.perf_counter()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
