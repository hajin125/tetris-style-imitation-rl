"""Run the full 15-run multi-seed RL experiment matrix (5 conditions x 3 seeds) and final evaluation.

Conditions:
  1. Pure PPO  (beta = 0.0)
  2. KL-PPO    (beta = 0.02)
  3. KL-PPO    (beta = 0.08)
  4. KL-PPO    (beta = 0.25)
  5. KL-GRPO   (beta = 0.08, critic-free)
Seeds: 42, 100, 2026
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

CONDITIONS = [
    ("ppo", 0.0, "ppo_beta0"),
    ("ppo", 0.02, "ppo_beta0.02"),
    ("ppo", 0.08, "ppo_beta0.08"),
    ("ppo", 0.25, "ppo_beta0.25"),
    ("grpo", 0.08, "grpo_beta0.08"),
]
SEEDS = [42, 100, 2026]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--total-steps", type=int, default=131072)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--eval-interval", type=int, default=8)
    p.add_argument("--eval-matches", type=int, default=96)
    p.add_argument("--bc-ckpt", default="runs/stage2_bc/best.pt")
    p.add_argument("--data-dir", default="data/5han_augmented")
    p.add_argument("--output-root", default="runs/rl")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--conditions", nargs="+", default=None, help="Optional subset of condition prefixes to run")
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    active_conds = [c for c in CONDITIONS if args.conditions is None or c[2] in args.conditions]
    # Run seed-major order (all conditions on seed 42 first, then 100, then 2026)
    jobs = [(algo, beta, f"{prefix}_seed{seed}", seed) for seed in SEEDS for algo, beta, prefix in active_conds]
    t_global = time.perf_counter()

    for idx, (algo, beta, run_name, seed) in enumerate(jobs, start=1):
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
            "--beta", str(beta),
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
        print(f"\n=== [{idx:02d}/{len(jobs)}] START {run_name} (algo={algo}, beta={beta}, seed={seed}) ===", flush=True)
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
        print("\n=== Running final 1v1 + Offline + Style Evaluation Suite ===", flush=True)
        eval_cmd = [
            sys.executable, "-u", "-m", "rl_eval.evaluate_suite",
            "--rl-root", str(out_root),
            "--bc-ckpt", args.bc_ckpt,
            "--data-dir", args.data_dir,
            "--output-dir", args.results_dir,
            "--matches", "192",
            "--ckpt-name", "last.pt",
        ]
        subprocess.run(eval_cmd, check=True)
    print(f"\n[ALL DONE] Total wall time: {(time.perf_counter() - t_global)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
