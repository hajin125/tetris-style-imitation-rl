"""Resumable orchestrator for final Stage 3 RL on top of Stage 2 BC v4 (SpatialAfterstateV5).

Runs:
  1. Offline Critic Pretraining on BC v4 -> runs/stage2_bc_v4/critic_pretrained.pt
  2. 5 Core Style-Preserving RL Algorithms x 3 Seeds (42, 100, 2026) -> runs/rl_v4/:
       - v4_ppo_beta0            : Pure PPO (Style Drift baseline)
       - v4_ppo_uniform0.08      : Uniform KL-PPO (Flat beta baseline)
       - v4_grpo_uniform0.08     : KL-GRPO (Critic-free baseline)
       - v4_dg_ppo_s0.45_d0.015  : Danger-Gated KL-PPO (Safe 5han lock + Crisis blunder pruning)
       - v4_gail_dg_ppo          : GAIL + Danger-Gated KL-PPO (Short-window sequence imitation + RL)
  3. Master v4 Evaluation Suite -> results/v4_final/ (Greedy T=0.0 + Stochastic Sparring T=1.0,
     192 X+ matches, 95% Student-t CI, 4-Phase Test, Season 2 X+ Style, Nonlinear Turing LR/RF/GB,
     Safe->Crisis KL Selectivity, and Board Health / Blunder Pruning metrics).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

V4_CONFIGS = {
    "v4_ppo_beta0": [
        "--algo", "ppo", "--gate-mode", "none", "--beta", "0.0", "--reward-mode", "linear",
    ],
    "v4_ppo_uniform0.08": [
        "--algo", "ppo", "--gate-mode", "none", "--beta", "0.08", "--reward-mode", "linear",
    ],
    "v4_grpo_uniform0.08": [
        "--algo", "grpo", "--gate-mode", "none", "--beta", "0.08", "--reward-mode", "linear",
    ],
    "v4_dg_ppo_s0.45_d0.015": [
        "--algo", "ppo", "--gate-mode", "sigmoid",
        "--beta-safe", "0.45", "--beta-danger", "0.015",
        "--gate-h0", "10.0", "--gate-g0", "4.0", "--gate-k0", "10.0",
        "--reward-mode", "linear",
    ],
    "v4_gail_dg_ppo": [
        "--algo", "ppo", "--gate-mode", "sigmoid",
        "--beta-safe", "0.45", "--beta-danger", "0.015",
        "--gate-h0", "10.0", "--gate-g0", "4.0", "--gate-k0", "10.0",
        "--reward-mode", "linear", "--use-gail", "--lambda-style", "0.015",
    ],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bc-ckpt", default="runs/stage2_bc_v4/bc_v4_hybrid_opp232k/best.pt")
    p.add_argument("--bc3-ckpt", default="runs/stage2_bc_v3/best.pt")
    p.add_argument("--critic-ckpt", default="runs/stage2_bc_v4/critic_pretrained.pt")
    p.add_argument("--output-root", default="runs/rl_v4")
    p.add_argument("--results-dir", default="results/v4_final")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--total-steps", type=int, default=131072)
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    critic_path = Path(args.critic_ckpt)
    t_global = time.perf_counter()

    # Step 1: Offline Critic Pretraining on BC v4
    if not critic_path.exists():
        print(f"=== [Step 1] Pretraining Offline Critic on BC v4 -> {critic_path} ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "rl_algo.critic_pretrain",
                "--bc-ckpt", args.bc_ckpt,
                "--output", str(critic_path),
            ],
            check=True,
        )

    conds = list(V4_CONFIGS.keys())
    jobs = [(prefix, seed) for seed in args.seeds for prefix in conds]

    for idx, (prefix, seed) in enumerate(jobs, start=1):
        run_name = f"{prefix}_seed{seed}"
        run_dir = out_root / run_name
        if (run_dir / "last.pt").exists():
            print(f"[{idx:02d}/{len(jobs)}] SKIP {run_name} (already completed)", flush=True)
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        extra_flags = list(V4_CONFIGS[prefix])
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
        print(f"\n=== Running Master v4 Evaluation Suite -> {args.results_dir} ===", flush=True)
        eval_cmd = [
            sys.executable, "-u", "-m", "rl_eval.evaluate_v3",
            "--bc-v3-ckpt", args.bc_ckpt,
            "--bc-label", "stage2_bc_v4",
            "--extra-bc-models", f"stage2_bc_v3={args.bc3_ckpt}",
            "--rl-root", str(out_root),
            "--groups", *conds,
            "--seeds", *[str(s) for s in args.seeds],
            "--temps", "0.0", "1.0",
            "--matches", "192",
            "--output-dir", args.results_dir,
            "--resume",
        ]
        subprocess.run(eval_cmd, check=True)
    print(f"\n[V4 FINAL ALL DONE] Total wall time: {(time.perf_counter()-t_global)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
