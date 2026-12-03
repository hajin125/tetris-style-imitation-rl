"""Stage 3 RL v3 Trainer: Danger-Gated KL-PPO / KL-GRPO + Offline Critic + X+ Pool + GAIL + Burst.

Supports:
  - SpatialActorCriticV4 (schema v4, Zero-Init Residual Adapters) & v3 fallback
  - Step 4.1: Offline Critic Pretraining initialization (--critic-ckpt)
  - Step 4.2: Danger-Gated KL (--gate-mode sigmoid/hard, beta_safe, beta_danger, h0=10, g0=4)
  - Step 4.3: Strong X+ Opponent Pool (40% Stage2 BC v3 @ T=0.20, 25% Self-Play @ T=0.25,
              25% v29 @ T=0.30, 10% Clean Spike Heuristic @ 4.8 PPS)
  - Step 5.1: GAIL-KL-PPO (--use-gail --lambda-style 0.015) with 1D-CNN+GRU 6-piece discriminator
  - Step 5.2: Reward Ablation (--reward-mode terminal | linear | burst)
  - Greedy (T=0.0) validation evaluation against X+ opponents
"""
import argparse
from collections import deque
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from inference import load_model
from rl_algo.actor_critic import (
    exact_categorical_kl,
    load_actor_critic,
    masked_log_prob_entropy,
)
from rl_algo.gail_discriminator import (
    GAIL_STEP_DIM,
    GAIL_WINDOW,
    ShortWindowStyleDiscriminator,
    load_expert_gail_windows,
    step_records_to_features,
    update_discriminator,
)
from rl_algo.train_rl import compute_kl_penalty, evaluate_offline_5han, pad_ref_logits, set_seed
from rl_env.vec_env import AsyncVec1v1Env
from split_protocol import read_split_reference
from v4_features import CachedReplayDatasetV4, collate_v4_batch, split_v4_with_reference


REWARD_PRESETS = {
    "terminal": {"attack_shaping": 0.0, "cancel_shaping": 0.0, "surge_shaping": 0.0, "burst_shaping": 0.0},
    "linear": {"attack_shaping": 0.005, "cancel_shaping": 0.005, "surge_shaping": 0.0, "burst_shaping": 0.0},
    "burst": {"attack_shaping": 0.003, "cancel_shaping": 0.003, "surge_shaping": 0.006, "burst_shaping": 0.004},
}


def load_val_loader_v4(data_dir: str, cache_dir: str, split_ref: str, batch_size: int = 128):
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    ds = CachedReplayDatasetV4(paths, cache_dir=cache_dir, username="5han", include_meta=False)
    ref = read_split_reference(split_ref)
    indices, partitions = split_v4_with_reference(ds, ref)
    val_ds = Subset(ds, indices["validation"])
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)
    return loader, partitions["train"]


def make_xplus_opponent_slots(num_envs: int, algo: str, group_size: int = 4) -> List[str]:
    """40% stage2_bc, 25% self_play, 25% base_bc (v29), 10% heuristic_spike."""
    if algo == "grpo":
        assert num_envs % group_size == 0
        n_groups = num_envs // group_size
        n_bc = round(n_groups * 0.40)
        n_sp = round(n_groups * 0.25)
        n_base = round(n_groups * 0.25)
        n_heur = max(0, n_groups - n_bc - n_sp - n_base)
        group_kinds = (
            ["stage2_bc"] * n_bc
            + ["self_play"] * n_sp
            + ["base_bc"] * n_base
            + ["heuristic_spike"] * n_heur
        )
        slots = []
        for g in group_kinds:
            slots.extend([g] * group_size)
        return slots
    else:
        n_bc = round(num_envs * 0.40)
        n_sp = round(num_envs * 0.25)
        n_base = round(num_envs * 0.25)
        n_heur = max(0, num_envs - n_bc - n_sp - n_base)
        return (
            ["stage2_bc"] * n_bc
            + ["self_play"] * n_sp
            + ["base_bc"] * n_base
            + ["heuristic_spike"] * n_heur
        )


def precompute_ref_logits_v4(obs_list: List[dict], ref_model, device: torch.device, chunk_size: int = 256) -> List[np.ndarray]:
    ref_model.eval()
    out_list: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(obs_list), chunk_size):
            chunk = obs_list[start : start + chunk_size]
            batch = collate_v4_batch(chunk)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = ref_model(**batch)["logits"].cpu().numpy()
            for i, ob in enumerate(chunk):
                k = len(ob["cand_piece"])
                out_list.append(logits[i, :k].astype(np.float32, copy=True))
    return out_list


@torch.inference_mode()
def evaluate_online_xplus(
    model,
    opp_models: Dict[str, torch.nn.Module],
    vec: AsyncVec1v1Env,
    device: torch.device,
    eval_specs: List[Tuple[int, str, float, float]],
    agent_temp: float = 0.0,
    opp_temps: Optional[Dict[str, float]] = None,
) -> dict:
    model.eval()
    num_envs = vec.num_envs
    completed = []
    idx = 0
    total_matches = len(eval_specs)
    ot = opp_temps if opp_temps is not None else {"stage2_bc": 0.20, "base_bc": 0.30}

    while idx < total_matches:
        batch_n = min(num_envs, total_matches - idx)
        specs = []
        active = [False] * num_envs
        for slot in range(num_envs):
            if slot < batch_n:
                specs.append(eval_specs[idx + slot])
                active[slot] = True
            else:
                specs.append(eval_specs[0])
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
    return {
        "eval_matches": len(completed),
        "eval_win_rate": float(np.mean([c["win"] for c in completed])),
        "eval_wr_stage2_bc": float(np.mean(by_opp.get("stage2_bc", [0.0]))),
        "eval_wr_base_bc": float(np.mean(by_opp.get("base_bc", [0.0]))),
        "eval_wr_spike": float(np.mean(by_opp.get("heuristic_spike", [0.0]))),
        "eval_wr_downstack": float(np.mean(by_opp.get("heuristic_downstack", [0.0]))),
        "eval_apm": float(np.mean([c["agent_apm"] for c in completed])),
        "eval_app": float(np.mean([c["agent_app"] for c in completed])),
        "eval_pieces": float(np.mean([c["agent_telemetry"]["pieces"] for c in completed])),
        "eval_holes": float(np.mean([c["agent_telemetry"]["mean_holes"] for c in completed])),
    }


def collect_ppo_rollout_v3(
    model,
    vec: AsyncVec1v1Env,
    obs_list: List[dict],
    opp_kinds: List[str],
    opp_models: Dict[str, torch.nn.Module],
    device: torch.device,
    rollout_steps: int,
    seed_counter: int,
    agent_pps: float,
    opp_temps: Dict[str, float],
    gamma: float,
    gae_lambda: float,
    rollout_temp: float = 0.85,
    env_step_bufs: Optional[List[deque]] = None,
    gail_disc: Optional[ShortWindowStyleDiscriminator] = None,
    lambda_style: float = 0.0,
):
    model.eval()
    num_envs = vec.num_envs
    buf_obs: List[List[dict]] = []
    buf_actions = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    buf_logps = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_dones = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    completed_infos = []
    gail_windows_collected: List[np.ndarray] = []
    gail_bonus_sum = 0.0
    gail_bonus_cnt = 0

    with torch.inference_mode():
        for t in range(rollout_steps):
            buf_obs.append(list(obs_list))
            batch = collate_v4_batch(obs_list)
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(**batch_gpu)
            logits = out["logits"]
            values = out["value"]
            mask = batch_gpu["cand_mask"]

            # Sample with rollout_temp (note: PPO ratio uses true policy logp at T=1.0 -> keep rollout_temp=1.0 for exact on-policy!)
            scaled = logits / rollout_temp if rollout_temp != 1.0 else logits
            probs = torch.softmax(scaled.masked_fill(~mask, -1e9), dim=-1)
            actions_t = torch.multinomial(probs, 1).squeeze(-1)
            logp_t, _ = masked_log_prob_entropy(logits, mask, actions_t)

            acts_list = actions_t.cpu().tolist()
            buf_actions[t] = acts_list
            buf_logps[t] = logp_t.cpu().numpy()
            buf_values[t] = values.cpu().numpy()

            next_obs, rews, dones, infos = vec.step_agents(
                acts_list, opp_models, device, opp_temperature=opp_temps
            )

            # Live GAIL short-window tactical style reward
            if env_step_bufs is not None:
                step_windows = []
                step_env_ids = []
                for i in range(num_envs):
                    rec = vec.last_step_records.get(i)
                    if rec is not None:
                        env_step_bufs[i].append(rec)
                        if len(env_step_bufs[i]) >= GAIL_WINDOW:
                            w_arr = step_records_to_features(list(env_step_bufs[i]))
                            step_windows.append(w_arr)
                            step_env_ids.append(i)
                if step_windows:
                    w_batch = np.stack(step_windows, axis=0)
                    gail_windows_collected.append(w_batch)
                    if gail_disc is not None and lambda_style > 0.0:
                        w_t = torch.from_numpy(w_batch).to(device, non_blocking=True)
                        s_rews = gail_disc.style_reward(w_t, scale=lambda_style).cpu().numpy()
                        for env_i, sr in zip(step_env_ids, s_rews):
                            rews[env_i] += float(sr)
                            gail_bonus_sum += float(sr)
                            gail_bonus_cnt += 1

            buf_rewards[t] = rews
            buf_dones[t] = dones.astype(np.float32)

            if dones.any():
                resets = []
                for idx in np.where(dones)[0]:
                    i = int(idx)
                    completed_infos.append(infos[i])
                    if env_step_bufs is not None:
                        env_step_bufs[i].clear()
                    ok = opp_kinds[i]
                    o_pps = 4.8 if ok.startswith("heuristic_") else None
                    resets.append((i, seed_counter, ok, agent_pps, o_pps))
                    seed_counter += 1
                new_obs = vec.reset_some(resets, opp_models, device, opp_temperature=opp_temps)
                for idx, ob in new_obs.items():
                    next_obs[idx] = ob
            obs_list = next_obs

        last_batch = {k: v.to(device, non_blocking=True) for k, v in collate_v4_batch(obs_list).items()}
        last_values = model(**last_batch)["value"].cpu().numpy()

    # GAE(gamma, lambda)
    advantages = np.zeros_like(buf_rewards)
    gae = np.zeros(num_envs, dtype=np.float32)
    for t in reversed(range(rollout_steps)):
        non_term = 1.0 - buf_dones[t]
        next_v = last_values if t == rollout_steps - 1 else buf_values[t + 1]
        delta = buf_rewards[t] + gamma * next_v * non_term - buf_values[t]
        gae = delta + gamma * gae_lambda * non_term * gae
        advantages[t] = gae
    returns = advantages + buf_values

    flat_obs = [buf_obs[t][i] for t in range(rollout_steps) for i in range(num_envs)]
    agent_wins = (
        np.concatenate(gail_windows_collected, axis=0)
        if gail_windows_collected
        else np.zeros((0, GAIL_WINDOW, GAIL_STEP_DIM), dtype=np.float32)
    )
    return {
        "obs": flat_obs,
        "actions": buf_actions.reshape(-1),
        "old_logps": buf_logps.reshape(-1),
        "advantages": advantages.reshape(-1),
        "returns": returns.reshape(-1),
        "old_values": buf_values.reshape(-1),
        "completed": completed_infos,
        "next_obs_list": obs_list,
        "seed_counter": seed_counter,
        "gail_windows": agent_wins,
        "gail_bonus_mean": gail_bonus_sum / max(1, gail_bonus_cnt),
    }


def collect_grpo_rollout_v3(
    model,
    vec: AsyncVec1v1Env,
    opp_kinds: List[str],
    opp_models: Dict[str, torch.nn.Module],
    device: torch.device,
    group_size: int,
    seed_counter: int,
    agent_pps: float,
    opp_pps_range: Tuple[float, float],
    opp_temps: Dict[str, float],
    rng: random.Random,
):
    model.eval()
    num_envs = vec.num_envs
    num_groups = num_envs // group_size
    specs = []
    for g in range(num_groups):
        shared_seed = seed_counter
        seed_counter += 1
        opp_kind = opp_kinds[g * group_size]
        shared_opp_pps = 4.8 if opp_kind.startswith("heuristic_") else rng.uniform(opp_pps_range[0], opp_pps_range[1])
        for _ in range(group_size):
            specs.append((shared_seed, opp_kind, agent_pps, shared_opp_pps))

    obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=opp_temps)
    active = [True] * num_envs
    ep_obs: List[List[dict]] = [[] for _ in range(num_envs)]
    ep_acts: List[List[int]] = [[] for _ in range(num_envs)]
    ep_logps: List[List[float]] = [[] for _ in range(num_envs)]
    ep_returns = np.zeros(num_envs, dtype=np.float32)
    completed_infos: List[Optional[dict]] = [None] * num_envs

    with torch.inference_mode():
        while any(active):
            act_indices = [i for i in range(num_envs) if active[i]]
            batch = collate_v4_batch([obs_list[i] for i in act_indices])
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = model(**batch_gpu)["logits"]
            mask = batch_gpu["cand_mask"]
            probs = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
            actions_t = torch.multinomial(probs, 1).squeeze(-1)
            logp_t, _ = masked_log_prob_entropy(logits, mask, actions_t)

            chosen = actions_t.cpu().tolist()
            logps = logp_t.cpu().tolist()
            actions_full = [0] * num_envs
            for slot, a, lp in zip(act_indices, chosen, logps):
                ep_obs[slot].append(obs_list[slot])
                ep_acts[slot].append(a)
                ep_logps[slot].append(lp)
                actions_full[slot] = a

            next_obs, rews, dones, infos = vec.step_agents(
                actions_full, opp_models, device, opp_temperature=opp_temps, active_mask=active
            )
            for slot in act_indices:
                ep_returns[slot] += rews[slot]
                if dones[slot]:
                    completed_infos[slot] = infos[slot]
                    active[slot] = False
            obs_list = next_obs

    flat_obs, flat_acts, flat_logps, flat_adv, flat_ret = [], [], [], [], []
    for g in range(num_groups):
        sl = slice(g * group_size, (g + 1) * group_size)
        g_rets = ep_returns[sl]
        mean_r, std_r = float(np.mean(g_rets)), float(np.std(g_rets))
        g_advs = (
            np.clip((g_rets - mean_r) / (std_r + 1e-6), -4.0, 4.0)
            if std_r > 1e-4
            else np.zeros(group_size, dtype=np.float32)
        )
        for offset in range(group_size):
            slot = g * group_size + offset
            n_steps = len(ep_obs[slot])
            if n_steps == 0:
                continue
            flat_obs.extend(ep_obs[slot])
            flat_acts.extend(ep_acts[slot])
            flat_logps.extend(ep_logps[slot])
            flat_adv.extend([float(g_advs[offset])] * n_steps)
            flat_ret.extend([float(g_rets[offset])] * n_steps)

    return {
        "obs": flat_obs,
        "actions": np.asarray(flat_acts, dtype=np.int64),
        "old_logps": np.asarray(flat_logps, dtype=np.float32),
        "advantages": np.asarray(flat_adv, dtype=np.float32),
        "returns": np.asarray(flat_ret, dtype=np.float32),
        "old_values": np.zeros(len(flat_obs), dtype=np.float32),
        "completed": [c for c in completed_infos if c is not None],
        "seed_counter": seed_counter,
        "gail_windows": np.zeros((0, GAIL_WINDOW, GAIL_STEP_DIM), dtype=np.float32),
        "gail_bonus_mean": 0.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=["ppo", "grpo"], required=True)
    p.add_argument("--beta", type=float, default=0.08)
    p.add_argument("--gate-mode", choices=["none", "sigmoid", "hard"], default="none")
    p.add_argument("--beta-safe", type=float, default=0.45)
    p.add_argument("--beta-danger", type=float, default=0.015)
    p.add_argument("--gate-h0", type=float, default=10.0)
    p.add_argument("--gate-g0", type=float, default=4.0)
    p.add_argument("--gate-k0", type=float, default=10.0)
    p.add_argument("--gate-tau-h", type=float, default=1.5)
    p.add_argument("--gate-tau-g", type=float, default=1.0)
    p.add_argument("--gate-tau-k", type=float, default=1.5)
    p.add_argument("--reward-mode", choices=["terminal", "linear", "burst"], default="linear")
    p.add_argument("--use-gail", action="store_true")
    p.add_argument("--lambda-style", type=float, default=0.015)
    p.add_argument("--gail-lr", type=float, default=3e-4)
    p.add_argument("--critic-ckpt", default=None, help="Optional offline-pretrained value_head checkpoint")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", required=True)
    p.add_argument("--output-root", default="runs/rl_v3")
    p.add_argument("--bc-ckpt", required=True)
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--total-steps", type=int, default=131072)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=128)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-step-kl", type=float, default=0.05)
    p.add_argument("--critic-warmup", type=int, default=None)
    p.add_argument("--self-play-interval", type=int, default=4)
    p.add_argument("--eval-interval", type=int, default=8)
    p.add_argument("--eval-matches", type=int, default=96)
    p.add_argument("--agent-pps", type=float, default=3.5)
    p.add_argument("--opp-pps-min", type=float, default=3.3)
    p.add_argument("--opp-pps-max", type=float, default=3.8)
    p.add_argument("--opp-temp-bc", type=float, default=0.20)
    p.add_argument("--opp-temp-sp", type=float, default=0.25)
    p.add_argument("--opp-temp-base", type=float, default=0.30)
    p.add_argument("--max-pieces", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.ent_coef is None:
        args.ent_coef = 0.002 if (args.gate_mode == "none" and args.beta == 0.0) else 0.0
    if args.critic_warmup is None:
        args.critic_warmup = 0 if args.critic_ckpt else 1

    gate_kwargs = {
        "h0": args.gate_h0, "g0": args.gate_g0, "k0": args.gate_k0,
        "tau_h": args.gate_tau_h, "tau_g": args.gate_tau_g, "tau_k": args.gate_tau_k,
    }
    out_dir = Path(args.output_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    print(
        f"[RL v3] {args.name} | algo={args.algo} gate={args.gate_mode}(b={args.beta},s={args.beta_safe},d={args.beta_danger},h0={args.gate_h0},g0={args.gate_g0}) "
        f"rew={args.reward_mode} gail={args.use_gail}({args.lambda_style}) critic_init={bool(args.critic_ckpt)} seed={args.seed}",
        flush=True,
    )

    model = load_actor_critic(args.bc_ckpt, device=device)
    if args.critic_ckpt:
        model.load_critic_checkpoint(args.critic_ckpt)
        print(f"  Loaded offline-pretrained critic from {args.critic_ckpt}", flush=True)

    ref_model = load_model(args.bc_ckpt, device=device)
    base_model = load_model(args.base_ckpt, device=device)
    self_play_model = load_model(args.bc_ckpt, device=device)
    for m in (ref_model, base_model, self_play_model):
        m.eval()
        for p_ in m.parameters():
            p_.requires_grad_(False)
    self_play_pool = [copy.deepcopy({k: v.cpu() for k, v in self_play_model.state_dict().items()})]

    opp_models = {"stage2_bc": ref_model, "base_bc": base_model, "self_play": self_play_model}
    eval_opp_models = {"stage2_bc": ref_model, "base_bc": base_model}
    opp_temps = {
        "stage2_bc": args.opp_temp_bc,
        "self_play": args.opp_temp_sp,
        "base_bc": args.opp_temp_base,
    }

    if args.algo == "ppo":
        optimizer = torch.optim.AdamW(
            [
                {"params": model.policy_parameters(), "lr": args.actor_lr},
                {"params": model.value_parameters(), "lr": args.critic_lr},
            ],
            weight_decay=1e-4,
        )
    else:
        for p_ in model.value_parameters():
            p_.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.policy_parameters(), lr=args.actor_lr, weight_decay=1e-4)

    val_loader, train_match_ids = load_val_loader_v4(args.data_dir, args.cache_dir, args.split_ref)

    # Optional Step 5.1 GAIL Short-Window Discriminator
    gail_disc = None
    gail_opt = None
    expert_windows = None
    env_step_bufs = None
    if args.use_gail and args.algo == "ppo":
        expert_windows = load_expert_gail_windows(args.cache_dir, train_match_ids=train_match_ids, window=GAIL_WINDOW)
        gail_disc = ShortWindowStyleDiscriminator().to(device)
        gail_opt = torch.optim.AdamW(gail_disc.parameters(), lr=args.gail_lr, weight_decay=1e-4)
        env_step_bufs = [deque(maxlen=GAIL_WINDOW) for _ in range(args.num_envs)]
        print(f"  [GAIL] Loaded {len(expert_windows)} real 5han train {GAIL_WINDOW}-piece windows", flush=True)

    rew_cfg = REWARD_PRESETS[args.reward_mode]
    env_kwargs = {
        "max_pieces": args.max_pieces,
        "agent_pps": args.agent_pps,
        "opp_pps_range": (args.opp_pps_min, args.opp_pps_max),
        **rew_cfg,
    }
    vec = AsyncVec1v1Env(num_envs=args.num_envs, num_workers=args.num_workers, env_kwargs=env_kwargs)
    opp_slots = make_xplus_opponent_slots(args.num_envs, args.algo, args.group_size)

    # Strong X+ Greedy (T=0.0) validation suite
    n_bc = args.eval_matches // 3
    n_base = args.eval_matches // 3
    n_rem = args.eval_matches - n_bc - n_base
    n_sp = n_rem // 2
    n_ds = n_rem - n_sp
    eval_specs: List[Tuple[int, str, float, float]] = []
    es = 95000
    for _ in range(n_bc):
        eval_specs.append((es, "stage2_bc", 3.5, 3.5)); es += 1
    for _ in range(n_base):
        eval_specs.append((es, "base_bc", 3.5, 3.6)); es += 1
    for _ in range(n_sp):
        eval_specs.append((es, "heuristic_spike", 3.5, 4.8)); es += 1
    for _ in range(n_ds):
        eval_specs.append((es, "heuristic_downstack", 3.5, 4.8)); es += 1

    t_start = time.perf_counter()
    init_off = evaluate_offline_5han(model, ref_model, val_loader, device, gate_kwargs=gate_kwargs)
    init_on = evaluate_online_xplus(model, eval_opp_models, vec, device, eval_specs, agent_temp=0.0, opp_temps=opp_temps)
    print(
        f"[Update 000 | steps=0] GREEDY eval_WR={init_on['eval_win_rate']*100:.1f}% "
        f"(vsBC={init_on['eval_wr_stage2_bc']*100:.1f}% base={init_on['eval_wr_base_bc']*100:.1f}% "
        f"spk={init_on['eval_wr_spike']*100:.1f}% ds={init_on['eval_wr_downstack']*100:.1f}%) "
        f"| RAW APM={init_on['eval_apm']:.1f} APP={init_on['eval_app']:.3f} | 5han_top1={init_off['val_top1']*100:.2f}%",
        flush=True,
    )

    seed_counter = args.seed * 100000 + 1
    obs_list = None
    if args.algo == "ppo":
        specs = [
            (seed_counter + i, opp_slots[i], args.agent_pps, 4.8 if opp_slots[i].startswith("heuristic_") else None)
            for i in range(args.num_envs)
        ]
        seed_counter += args.num_envs
        obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=opp_temps)

    history = [{"update": 0, "total_steps": 0, "elapsed_sec": round(time.perf_counter() - t_start, 2), **init_off, **init_on}]
    total_steps = 0
    update = 0
    best_score = -1e9

    try:
        while total_steps < args.total_steps:
            update += 1
            t_u0 = time.perf_counter()

            if args.algo == "ppo":
                roll = collect_ppo_rollout_v3(
                    model, vec, obs_list, opp_slots, opp_models, device,
                    args.rollout_steps, seed_counter, args.agent_pps, opp_temps,
                    args.gamma, args.gae_lambda, rollout_temp=1.0,
                    env_step_bufs=env_step_bufs,
                    gail_disc=(gail_disc if update > 1 else None),
                    lambda_style=args.lambda_style,
                )
                obs_list = roll["next_obs_list"]
                seed_counter = roll["seed_counter"]
            else:
                roll = collect_grpo_rollout_v3(
                    model, vec, opp_slots, opp_models, device,
                    args.group_size, seed_counter, args.agent_pps,
                    (args.opp_pps_min, args.opp_pps_max), opp_temps, rng,
                )
                seed_counter = roll["seed_counter"]

            n_samples = len(roll["obs"])
            if n_samples < 32:
                continue
            total_steps += n_samples
            t_roll = time.perf_counter() - t_u0

            # Update GAIL discriminator on latest agent windows vs real 5han windows
            disc_stats = {}
            if gail_disc is not None and len(roll["gail_windows"]) >= 32:
                disc_stats = update_discriminator(
                    gail_disc, gail_opt, expert_windows, roll["gail_windows"], device,
                    steps=(20 if update == 1 else 8), batch_size=128,
                )

            ref_logits_list = precompute_ref_logits_v4(roll["obs"], ref_model, device)
            actions_np = roll["actions"]
            old_logps_np = roll["old_logps"]
            returns_np = roll["returns"]
            adv_np = roll["advantages"].copy()
            if args.algo == "ppo":
                adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

            ev = 0.0
            if args.algo == "ppo":
                var_y = float(np.var(returns_np))
                ev = 1.0 - float(np.var(returns_np - roll["old_values"])) / (var_y + 1e-8) if var_y > 1e-8 else 0.0

            frac = max(0.1, 1.0 - total_steps / max(1, args.total_steps * 1.05))
            if args.algo == "ppo":
                optimizer.param_groups[0]["lr"] = args.actor_lr * frac
                optimizer.param_groups[1]["lr"] = args.critic_lr * frac
            else:
                optimizer.param_groups[0]["lr"] = args.actor_lr * frac

            critic_only = (args.algo == "ppo" and update <= args.critic_warmup)
            model.detach_value_backbone = critic_only
            model.train()

            pg_losses, vf_losses, kl_bcs, kl_safes, kl_dangers, entropies, step_kls, clip_fracs = [], [], [], [], [], [], [], []
            epochs_done = 0

            for ep in range(args.ppo_epochs):
                perm = np.random.permutation(n_samples)
                ep_step_kls = []
                for start in range(0, n_samples, args.minibatch_size):
                    mb_idx = perm[start : start + args.minibatch_size]
                    if len(mb_idx) < 8:
                        continue
                    mb_obs = [roll["obs"][i] for i in mb_idx]
                    batch = collate_v4_batch(mb_obs)
                    batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    mask = batch_gpu["cand_mask"]
                    max_k = mask.shape[1]

                    mb_acts = torch.from_numpy(actions_np[mb_idx]).to(device, non_blocking=True)
                    mb_old_lp = torch.from_numpy(old_logps_np[mb_idx]).to(device, non_blocking=True)
                    mb_adv = torch.from_numpy(adv_np[mb_idx]).to(device, non_blocking=True)
                    mb_ret = torch.from_numpy(returns_np[mb_idx]).to(device, non_blocking=True)
                    mb_ref_logits = pad_ref_logits([ref_logits_list[i] for i in mb_idx], max_k, device)

                    out = model(**batch_gpu)
                    logits = out["logits"]
                    new_lp, ent = masked_log_prob_entropy(logits, mask, mb_acts)
                    log_ratio = new_lp - mb_old_lp
                    ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))

                    kl_penalty, kl_diag = compute_kl_penalty(
                        logits, mb_ref_logits, mask,
                        batch_gpu["board"], batch_gpu["incoming_garbage"],
                        gate_mode=args.gate_mode,
                        beta=args.beta,
                        beta_safe=args.beta_safe,
                        beta_danger=args.beta_danger,
                        gate_kwargs=gate_kwargs,
                    )
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        clip_f = ((ratio - 1.0).abs() > args.clip_eps).float().mean().item()
                        ep_step_kls.append(approx_kl)

                    if critic_only:
                        vf_loss = 0.5 * F.mse_loss(out["value"], mb_ret)
                        loss = vf_loss
                        pg_val = 0.0
                    else:
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv
                        pg_loss = -torch.min(surr1, surr2).mean()
                        pg_val = float(pg_loss.item())
                        if args.algo == "ppo":
                            vf_loss = 0.5 * F.mse_loss(out["value"], mb_ret)
                            loss = pg_loss + args.vf_coef * vf_loss + kl_penalty - args.ent_coef * ent.mean()
                        else:
                            vf_loss = torch.zeros((), device=device)
                            loss = pg_loss + kl_penalty - args.ent_coef * ent.mean()

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(pg_val)
                    vf_losses.append(float(vf_loss.item()))
                    kl_bcs.append(kl_diag["kl_mean"])
                    if not math.isnan(kl_diag["kl_safe"]):
                        kl_safes.append(kl_diag["kl_safe"])
                    if not math.isnan(kl_diag["kl_danger"]):
                        kl_dangers.append(kl_diag["kl_danger"])
                    entropies.append(float(ent.mean().item()))
                    step_kls.append(approx_kl)
                    clip_fracs.append(clip_f)

                epochs_done = ep + 1
                if not critic_only and ep_step_kls and np.mean(ep_step_kls) > args.target_step_kl:
                    break

            model.detach_value_backbone = False
            t_upd = time.perf_counter() - t_u0 - t_roll

            if update % args.self_play_interval == 0:
                snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("value_head.")}
                self_play_pool.append(snap)
                if len(self_play_pool) > 4:
                    self_play_pool.pop(0)
            self_play_model.load_state_dict(rng.choice(self_play_pool))
            self_play_model.eval()

            comp = roll["completed"]
            train_wr = float(np.mean([c["win"] for c in comp])) if comp else 0.5
            train_apm = float(np.mean([c["agent_apm"] for c in comp])) if comp else 0.0
            train_app = float(np.mean([c["agent_app"] for c in comp])) if comp else 0.0

            log_row = {
                "update": update,
                "total_steps": total_steps,
                "completed_matches": len(comp),
                "train_win_rate": train_wr,
                "train_apm": train_apm,
                "train_app": train_app,
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
                "train_kl_bc": float(np.mean(kl_bcs)) if kl_bcs else 0.0,
                "train_kl_safe": float(np.mean(kl_safes)) if kl_safes else 0.0,
                "train_kl_danger": float(np.mean(kl_dangers)) if kl_dangers else 0.0,
                "entropy": float(np.mean(entropies)) if entropies else 0.0,
                "step_kl": float(np.mean(step_kls)) if step_kls else 0.0,
                "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "explained_var": ev,
                "epochs_done": epochs_done,
                "gail_bonus_mean": roll["gail_bonus_mean"],
                **disc_stats,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }

            export_cfg = {
                "name": args.name, "algo": args.algo, "beta": args.beta,
                "gate_mode": args.gate_mode, "beta_safe": args.beta_safe, "beta_danger": args.beta_danger,
                **gate_kwargs, "reward_mode": args.reward_mode,
                "use_gail": args.use_gail, "lambda_style": args.lambda_style,
                "critic_pretrained": bool(args.critic_ckpt), "seed": args.seed,
            }

            do_eval = (update % args.eval_interval == 0) or (total_steps >= args.total_steps)
            if do_eval:
                off_m = evaluate_offline_5han(model, ref_model, val_loader, device, gate_kwargs=gate_kwargs)
                on_m = evaluate_online_xplus(model, eval_opp_models, vec, device, eval_specs, agent_temp=0.0, opp_temps=opp_temps)
                log_row.update(off_m)
                log_row.update(on_m)
                if args.algo == "ppo" and total_steps < args.total_steps:
                    specs = [
                        (seed_counter + i, opp_slots[i], args.agent_pps, 4.8 if opp_slots[i].startswith("heuristic_") else None)
                        for i in range(args.num_envs)
                    ]
                    seed_counter += args.num_envs
                    obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=opp_temps)
                    if env_step_bufs is not None:
                        for b_ in env_step_bufs:
                            b_.clear()

                score = on_m["eval_win_rate"] - 0.1 * (args.beta if args.gate_mode == "none" else args.beta_safe) * off_m["val_kl_safe"]
                if score > best_score:
                    best_score = score
                    torch.save(model.export_policy_checkpoint(config=export_cfg, meta=dict(log_row)), out_dir / "best.pt")

                gail_str = f" gAcc={disc_stats.get('disc_acc', 0.5)*100:.0f}%" if gail_disc is not None else ""
                print(
                    f"[Update {update:03d} | steps={total_steps:6d}] ({t_roll:.1f}s+{t_upd:.1f}s) "
                    f"trWR={train_wr*100:.1f}% kl_s/d={log_row['train_kl_safe']:.3f}/{log_row['train_kl_danger']:.3f} ev={ev:.2f}{gail_str} | "
                    f"GREEDY WR={on_m['eval_win_rate']*100:.1f}% (vsBC={on_m['eval_wr_stage2_bc']*100:.1f}% base={on_m['eval_wr_base_bc']*100:.1f}%) "
                    f"RAW APP={on_m['eval_app']:.3f} | 5han={off_m['val_top1']*100:.2f}%",
                    flush=True,
                )
            else:
                print(
                    f"[Update {update:03d} | steps={total_steps:6d}] ({t_roll:.1f}s+{t_upd:.1f}s) "
                    f"m={len(comp):2d} trWR={train_wr*100:.1f}% RAW_APP={train_app:.3f} "
                    f"kl_s/d={log_row['train_kl_safe']:.3f}/{log_row['train_kl_danger']:.3f} ent={log_row['entropy']:.3f} ev={ev:.2f}",
                    flush=True,
                )

            history.append(log_row)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        final_meta = dict(history[-1])
        final_ckpt = model.export_policy_checkpoint(config=export_cfg, meta=final_meta)
        torch.save(final_ckpt, out_dir / "last.pt")
        if not (out_dir / "best.pt").exists():
            torch.save(final_ckpt, out_dir / "best.pt")
        (out_dir / "config.json").write_text(
            json.dumps({"player": "5han", "model_type": "v4", "feature_schema": 4, "name": args.name, **vars(args)}, indent=2),
            encoding="utf-8",
        )
        print(
            f"[RL v3] Finished {args.name} in {time.perf_counter()-t_start:.1f}s | "
            f"Final GREEDY WR={final_meta.get('eval_win_rate',0)*100:.1f}% RAW_APP={final_meta.get('eval_app',0):.3f} "
            f"val_top1={final_meta.get('val_top1',0)*100:.2f}%",
            flush=True,
        )
    finally:
        vec.close()


if __name__ == "__main__":
    main()
