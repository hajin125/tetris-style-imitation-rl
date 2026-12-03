"""Resumable orchestrator for Step 4 & Step 5 v3 RL experiments and final 3-seed CI confirmation.

Stages:
  --stage explore : Single-seed (seed=42) validation of:
      Step 4 Core   : v3_ppo_beta0, v3_ppo_uniform0.08, v3_grpo_uniform0.08, v3_dg_ppo_s0.45_d0.015
      Step 5 Bonus  : v3_gail_dg_ppo (Short-Window 1D-CNN+GRU Discriminator)
      Step 5 Reward : v3_dg_ppo_terminal (Pure Terminal +-1), v3_dg_ppo_burst (Surge/Burst bonus)
  --stage confirm : Expands chosen --winners to seeds [42, 100, 2026] + final 3-seed 95% CI eval.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

V3_CONFIGS = {
    "v3_ppo_beta0": [
        "--algo", "ppo", "--gate-mode", "none", "--beta", "0.0", "--reward-mode", "linear",
    ],
    "v3_ppo_uniform0.08": [
        "--algo", "ppo", "--gate-mode", "none", "--beta", "0.08", "--reward-mode", "linear",
    ],
    "v3_grpo_uniform0.08": [
        "--algo", "grpo", "--gate-mode", "none", "--beta", "0.08", "--reward-mode", "linear",
    ],
    "v3_dg_ppo_s0.45_d0.015": [
        "--algo", "ppo", "--gate-mode", "sigmoid",
        "--beta-safe", "0.45", "--beta-danger", "0.015",
        "--gate-h0", "10.0", "--gate-g0", "4.0", "--gate-k0", "10.0",
        "--reward-mode", "linear",
    ],
    "v3_gail_dg_ppo": [
        "--algo", "ppo", "--gate-mode", "sigmoid",
        "--beta-safe", "0.45", "--beta-danger", "0.015",
        "--gate-h0", "10.0", "--gate-g0", "4.0", "--gate-k0", "10.0",
        "--reward-mode", "linear", "--use-gail", "--lambda-style", "0.015",
    ],
    "v3_dg_ppo_terminal": [
        "--algo", "ppo", "--gate-mode", "sigmoid",
        "--beta-safe", "0.45", "--beta-danger", "0.015",
        "--gate-h0", "10.0", "--gate-g0", "4.0", "--gate-k0", "10.0",
        "--reward-mode", "terminal",
    ],
    "v3_dg_ppo_burst": [
        "--algo", "ppo", "--gate-mode", "sigmoid",
        "--beta-safe", "0.45", "--beta-danger", "0.015",
        "--gate-h0", "10.0", "--gate-g0", "4.0", "--gate-k0", "10.0",
        "--reward-mode", "burst",
    ],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["explore", "confirm"], default="explore")
    p.add_argument("--bc-ckpt", required=True, help="Winning Stage 2 BC v3 checkpoint")
    p.add_argument("--critic-ckpt", default="runs/stage2_bc_v3/critic_pretrained.pt")
    p.add_argument("--output-root", default="runs/rl_v3")
    p.add_argument("--results-dir", default="results/v3_final")
    p.add_argument("--winners", nargs="+", default=None, help="Condition prefixes for confirm stage")
    p.add_argument("--seed-cache-from", default=None, help="Optional eval_v3.json to reuse seed42 eval entries")
    p.add_argument("--total-steps", type=int, default=131072)
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    critic_path = Path(args.critic_ckpt)

    # Step 4.1: Auto-run offline critic pretraining if checkpoint does not exist yet
    if not critic_path.exists():
        print(f"=== [Step 4.1] Pretraining Offline Critic -> {critic_path} ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "rl_algo.critic_pretrain",
                "--bc-ckpt", args.bc_ckpt,
                "--output", str(critic_path),
            ],
            check=True,
        )

    if args.stage == "explore":
        seeds = [42]
        conds = list(V3_CONFIGS.keys())
        eval_temps = ["0.0", "1.0"]
    else:
        seeds = [42, 100, 2026]
        conds = args.winners or [
            "v3_ppo_beta0",
            "v3_ppo_uniform0.08",
            "v3_grpo_uniform0.08",
            "v3_dg_ppo_s0.45_d0.015",
            "v3_gail_dg_ppo",
        ]
        eval_temps = ["0.0", "1.0"]

    jobs = [(prefix, seed) for seed in seeds for prefix in conds]
    t_global = time.perf_counter()

    for idx, (prefix, seed) in enumerate(jobs, start=1):
        run_name = f"{prefix}_seed{seed}"
        run_dir = out_root / run_name
        if (run_dir / "last.pt").exists():
            print(f"[{idx:02d}/{len(jobs)}] SKIP {run_name} (already completed)", flush=True)
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        extra_flags = list(V3_CONFIGS[prefix])
        cmd = [
            sys.executable, "-u", "-m", "rl_algo.train_rl_v3",
            *extra_flags,
            "--name", run_name,
            "--seed", str(seed),
            "--bc-ckpt", args.bc_ckpt,
            "--output-root", str(out_root),
            "--total-steps", str(args.total_steps),
        ]
        if "--algo" in extra_flags and extra_flags[extra_flags.index("--algo") + 1] == "ppo":
            cmd.extend(["--critic-ckpt", str(critic_path)])

        print(f"\n=== [{idx:02d}/{len(jobs)}] START {run_name} ===", flush=True)
        t0 = time.perf_counter()
        log_path = run_dir / "train.log"
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if line.startswith("[Update ") or line.startswith("[RL v3]") or line.startswith("  [GAIL]"):
                    print("  " + line.rstrip(), flush=True)
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Run {run_name} failed (rc={rc}); see {log_path}")
        print(
            f"=== [{idx:02d}/{len(jobs)}] DONE {run_name} in {(time.perf_counter()-t0)/60:.1f}m "
            f"(elapsed {(time.perf_counter()-t_global)/60:.1f}m) ===",
            flush=True,
        )

    if not args.skip_eval:
        print(f"\n=== Running Master v3 Evaluation Suite -> {args.results_dir} ===", flush=True)
        eval_cmd = [
            sys.executable, "-u", "-m", "rl_eval.evaluate_v3",
            "--bc-v3-ckpt", args.bc_ckpt,
            "--rl-root", str(out_root),
            "--groups", *conds,
            "--seeds", *[str(s) for s in seeds],
            "--temps", *eval_temps,
            "--matches", "192",
            "--output-dir", args.results_dir,
            "--resume",
        ]
        if args.seed_cache_from:
            eval_cmd.extend(["--seed-cache-from", args.seed_cache_from])
        subprocess.run(eval_cmd, check=True)
    print(f"\n[V3 ALL DONE] Total wall time: {(time.perf_counter()-t_global)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
