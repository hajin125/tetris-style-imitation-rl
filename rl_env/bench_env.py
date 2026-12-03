"""Benchmark FastBoard MoveGen and parallel AsyncVec1v1Env throughput on GPU."""
import argparse
import time
import numpy as np
import torch

from dataset import collate_tetris_batch
from inference import load_model
from rl_env.fast_board import FastBoard, SEASON2_LEAGUE_RULES, fast_generate_decision_candidates
from rl_env.vec_env import AsyncVec1v1Env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--steps", type=int, default=3200)
    args = p.parse_args()

    fb = FastBoard()
    t0 = time.perf_counter()
    n = 300
    for i in range(n):
        fast_generate_decision_candidates(fb, i % 7, (i + 1) % 7, [(i + 2) % 7], 0, -1, SEASON2_LEAGUE_RULES)
    dt = time.perf_counter() - t0
    print(f"Single-core FastBoard MoveGen: {n/dt:.1f} dec/s ({n/dt/125:.1f}x vs old 125 dec/s)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pi_bc = load_model("runs/stage2_bc/best.pt", device=device)
    pi_base = load_model("runs/5han/v29/archive_pretrain_seed42/best.pt", device=device)
    opp_models = {"base_bc": pi_base}

    num_envs = args.num_envs
    vec = AsyncVec1v1Env(num_envs=num_envs, num_workers=args.num_workers)
    opp_kinds = (["base_bc"] * 4 + ["heuristic_aggro"] * 2 + ["heuristic_downstack"] * 2) * (num_envs // 8)
    seed_counter = 1000
    specs = [(seed_counter + i, opp_kinds[i], 3.5, None) for i in range(num_envs)]
    seed_counter += num_envs
    obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=0.85)

    t0 = time.perf_counter()
    total_agent_steps = 0
    completed = []
    target_steps = args.steps

    with torch.inference_mode():
        while total_agent_steps < target_steps:
            batch = {k: v.to(device, non_blocking=True) for k, v in collate_tetris_batch(obs_list).items()}
            logits = pi_bc(**batch)["logits"]
            probs = torch.softmax(logits, dim=-1)
            acts = torch.multinomial(probs, 1).squeeze(-1).cpu().tolist()
            obs_list, rews, dones, infos = vec.step_agents(acts, opp_models, device, opp_temperature=0.85)
            total_agent_steps += num_envs
            if dones.any():
                resets = []
                for i in np.where(dones)[0]:
                    completed.append(infos[int(i)])
                    resets.append((int(i), seed_counter, opp_kinds[int(i)], 3.5, None))
                    seed_counter += 1
                new_obs = vec.reset_some(resets, opp_models, device, opp_temperature=0.85)
                for idx, ob in new_obs.items():
                    obs_list[idx] = ob

    dt = time.perf_counter() - t0
    vec.close()
    print(f"VecEnv ({num_envs} envs, {args.num_workers} workers, {device}): {total_agent_steps} agent steps in {dt:.2f}s = {total_agent_steps/dt:.1f} agent-steps/s", flush=True)
    if completed:
        wins = np.mean([c["win"] for c in completed])
        by_opp = {}
        for c in completed:
            by_opp.setdefault(c["opp_kind"], []).append(c["win"])
        print(
            f"Completed {len(completed)} matches | Stage2 BC win_rate={wins*100:.1f}% "
            f"| mean_pcs={np.mean([c['agent_telemetry']['pieces'] for c in completed]):.1f} "
            f"| mean_app={np.mean([c['agent_app'] for c in completed]):.3f} "
            f"| mean_apm={np.mean([c['agent_apm'] for c in completed]):.1f}",
            flush=True,
        )
        for ok, ws in by_opp.items():
            print(f"   vs {ok:20s}: n={len(ws):2d}, WR={np.mean(ws)*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
