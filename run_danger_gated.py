"""Resumable orchestrator for Danger-Gated KL-PPO / KL-GRPO experiments.

Stage 1 (--stage explore):
  Fast single-seed (seed=42) exploration across 4 Danger-Gated variants:
    1. dg_ppo_sigmoid_s0.5_d0.01  (smooth sigmoid, beta_safe=0.50, beta_danger=0.01)
    2. dg_ppo_sigmoid_s1_d0.01    (strict sigmoid, beta_safe=1.00, beta_danger=0.01)
    3. dg_ppo_hard_s0.5_d0.01     (hard threshold ablation, beta_safe=0.50, beta_danger=0.01)
    4. dg_grpo_sigmoid_s0.5_d0.01 (critic-free GRPO generalization, beta_safe=0.50, beta_danger=0.01)
  Followed by full Safe-vs-Crisis KL + 192-match multi-temperature (0.0, 0.5, 1.0) evaluation.

Stage 2 (--stage confirm --winner <prefix>):
  Expands ONLY the winning variant to seeds 100 and 2026 for 3-seed 95% Student-t CI.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

DG_CONDITIONS = {
    "dg_ppo_sigmoid_s0.25_d0.005": ("ppo", "sigmoid", 0.25, 0.005),
    "dg_ppo_sigmoid_s0.5_d0.01": ("ppo", "sigmoid", 0.50, 0.01),
    "dg_ppo_sigmoid_s1_d0.01": ("ppo", "sigmoid", 1.00, 0.01),
    "dg_ppo_hard_s0.5_d0.01": ("ppo", "hard", 0.50, 0.01),
    "dg_grpo_sigmoid_s0.5_d0.01": ("grpo", "sigmoid", 0.50, 0.01),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["explore", "confirm"], default="explore")
    p.add_argument("--winner", nargs="+", default=None, help="Winning condition prefix(es) to expand in confirm stage")
    p.add_argument("--total-steps", type=int, default=131072)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--eval-interval", type=int, default=8)
    p.add_argument("--eval-matches", type=int, default=96)
    p.add_argument("--bc-ckpt", default="runs/stage2_bc_expanded/best.pt")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--output-root", default="runs/rl_dg")
    p.add_argument("--uniform-root", default="runs/rl_expanded")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "explore":
        seeds = [42]
        cond_names = list(DG_CONDITIONS.keys())
        results_dir = args.results_dir or "results_dg"
    else:
        if not args.winner or any(w not in DG_CONDITIONS for w in args.winner):
            raise ValueError(f"--winner entries must be in {list(DG_CONDITIONS.keys())}")
        seeds = [42, 100, 2026]
        cond_names = list(args.winner)
        results_dir = args.results_dir or "results_final"

    jobs = [(prefix, DG_CONDITIONS[prefix], seed) for seed in seeds for prefix in cond_names]
    t_global = time.perf_counter()

    for idx, (prefix, (algo, gmode, b_safe, b_dng), seed) in enumerate(jobs, start=1):
        run_name = f"{prefix}_seed{seed}"
        run_dir = out_root / run_name
        last_pt = run_dir / "last.pt"
        if last_pt.exists():
            print(f"[{idx:02d}/{len(jobs)}] SKIP {run_name} (already completed: {last_pt})", flush=True)
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"
        cmd = [
            sys.executable, "-u", "-m", "rl_algo.train_rl",
            "--algo", algo,
            "--gate-mode", gmode,
            "--beta-safe", str(b_safe),
            "--beta-danger", str(b_dng),
            "--seed", str(seed),
            "--name", run_name,
            "--bc-ckpt", args.bc_ckpt,
            "--data-dir", args.data_dir,
            "--output-root", str(out_root),
            "--total-steps", str(args.total_steps),
            "--actor-lr", str(args.actor_lr),
            "--critic-lr", str(args.critic_lr),
            "--eval-interval", str(args.eval_interval),
            "--eval-matches", str(args.eval_matches),
        ]
        print(
            f"\n=== [{idx:02d}/{len(jobs)}] START {run_name} "
            f"(algo={algo}, gate={gmode}, beta_safe={b_safe}, beta_danger={b_dng}, seed={seed}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                lf.write(line)
                if line.startswith("[Update ") or line.startswith("[RL]"):
                    print("  " + line.rstrip(), flush=True)
            rc = proc.wait()
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"Run {run_name} failed with exit code {rc}; see {log_path}")
        elapsed_min = (time.perf_counter() - t_global) / 60.0
        print(f"=== [{idx:02d}/{len(jobs)}] DONE {run_name} in {dt/60:.1f} min (total elapsed {elapsed_min:.1f} min) ===", flush=True)

    if not args.skip_eval:
        print(f"\n=== Running Danger-Gated Evaluation Suite -> {results_dir} ===", flush=True)
        eval_cmd = [
            sys.executable, "-u", "-m", "rl_eval.evaluate_danger_gated",
            "--dg-root", str(out_root),
            "--uniform-root", args.uniform_root,
            "--bc-ckpt", args.bc_ckpt,
            "--data-dir", args.data_dir,
            "--output-dir", results_dir,
            "--seeds", *[str(s) for s in seeds],
            "--temps", "0.0", "0.5", "1.0",
            "--matches", "192",
            "--ckpt-name", "last.pt",
            "--resume",
        ]
        if args.stage == "confirm":
            eval_cmd.extend(["--dg-groups", *cond_names, "--seed-cache-from", "results_dg/eval_danger_gated.json"])
        subprocess.run(eval_cmd, check=True)
    print(f"\n[ALL DONE] Total wall time: {(time.perf_counter() - t_global)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
