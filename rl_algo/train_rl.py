"""Unified KL-PPO and KL-GRPO trainer for TETR.IO Season 2 1v1 playstyle-preserving RL.

Supports:
  - Pure PPO (--algo ppo --beta 0.0)
  - KL-PPO   (--algo ppo --beta 0.02 / 0.08 / 0.25)
  - KL-GRPO  (--algo grpo --beta 0.08, critic-free group-relative advantages)

Uses exact analytical per-state Categorical KL(pi_theta || pi_BC) over variable-K
legal placements and batched GPU Opponent Pool (50% pi_base, 30% Self-Play, 20% Heuristic).
"""
import argparse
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

from dataset import CachedReplayDataset, collate_tetris_batch
from inference import load_model
from rl_algo.actor_critic import (
    SpatialActorCritic,
    exact_categorical_kl,
    masked_log_prob_entropy,
)
from rl_algo.danger_gate import compute_danger_score, interpolate_beta
from rl_env.vec_env import AsyncVec1v1Env
from split_protocol import read_split_reference, split_with_reference


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_val_loader(data_dir: str, split_ref: str, cache_dir: str = "data/cache", batch_size: int = 128):
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    ds = CachedReplayDataset(paths, cache_dir=cache_dir, username="5han")
    ds.sources = [{"file": str(p), "sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest()} for p in paths]
    ref = read_split_reference(split_ref)
    indices, _ = split_with_reference(ds, ref, "5han")
    val_ds = Subset(ds, indices["validation"])
    return DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_tetris_batch, num_workers=0)


def compute_kl_penalty(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    mask: torch.Tensor,
    board: torch.Tensor,
    incoming_garbage: torch.Tensor,
    *,
    gate_mode: str = "none",
    beta: float = 0.08,
    beta_safe: float = 0.50,
    beta_danger: float = 0.01,
    gate_kwargs: Optional[dict] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute scalar KL penalty loss (uniform or Danger-Gated) plus safe/danger diagnostics."""
    kl_vec = exact_categorical_kl(logits, ref_logits, mask)
    gkw = dict(gate_kwargs or {})
    score_mode = "sigmoid" if gate_mode == "none" else gate_mode
    danger_vec, _ = compute_danger_score(board, incoming_garbage, mode=score_mode, **gkw)

    if gate_mode == "none":
        beta_vec = torch.full_like(kl_vec, float(beta))
    else:
        beta_vec = interpolate_beta(danger_vec, float(beta_safe), float(beta_danger))

    kl_loss = (beta_vec * kl_vec).mean()

    with torch.no_grad():
        safe_mask = danger_vec < 0.3
        danger_mask = danger_vec >= 0.5
        kl_safe = float(kl_vec[safe_mask].mean().item()) if safe_mask.any() else float("nan")
        kl_danger = float(kl_vec[danger_mask].mean().item()) if danger_mask.any() else float("nan")
        diag = {
            "kl_mean": float(kl_vec.mean().item()),
            "kl_safe": kl_safe,
            "kl_danger": kl_danger,
            "danger_mean": float(danger_vec.mean().item()),
            "danger_frac": float(danger_mask.float().mean().item()),
            "beta_eff": float(beta_vec.mean().item()),
        }
    return kl_loss, diag


@torch.inference_mode()
def evaluate_offline_5han(model, ref_model, val_loader, device, gate_kwargs: Optional[dict] = None) -> dict:
    model.eval()
    gkw = dict(gate_kwargs or {})
    total = top1 = top3 = 0
    nll_sum = kl_sum = 0.0
    safe_n = danger_n = 0
    safe_kl_sum = danger_kl_sum = 0.0
    safe_top1 = danger_top1 = 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        out = model(**batch)
        ref_out = ref_model(**batch)
        logits = out["logits"]
        mask = batch["cand_mask"]
        log_probs = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
        nll_sum += F.nll_loss(log_probs, target, reduction="sum").item()
        kl_vec = exact_categorical_kl(logits, ref_out["logits"], mask)
        kl_sum += kl_vec.sum().item()
        correct1 = logits.argmax(dim=-1) == target
        top1 += correct1.sum().item()
        k3 = min(3, logits.shape[-1])
        top3 += (logits.topk(k3, dim=-1).indices == target[:, None]).any(dim=-1).sum().item()
        total += target.numel()

        danger_vec, _ = compute_danger_score(batch["board"], batch["incoming_garbage"], mode="sigmoid", **gkw)
        sm = danger_vec < 0.3
        dm = danger_vec >= 0.5
        if sm.any():
            safe_n += int(sm.sum().item())
            safe_kl_sum += float(kl_vec[sm].sum().item())
            safe_top1 += int(correct1[sm].sum().item())
        if dm.any():
            danger_n += int(dm.sum().item())
            danger_kl_sum += float(kl_vec[dm].sum().item())
            danger_top1 += int(correct1[dm].sum().item())
    return {
        "val_top1": top1 / max(1, total),
        "val_top3": top3 / max(1, total),
        "val_nll": nll_sum / max(1, total),
        "val_kl_bc": kl_sum / max(1, total),
        "val_kl_safe": safe_kl_sum / max(1, safe_n),
        "val_kl_danger": danger_kl_sum / max(1, danger_n),
        "val_top1_safe": safe_top1 / max(1, safe_n),
        "val_top1_danger": danger_top1 / max(1, danger_n),
    }


@torch.inference_mode()
def evaluate_online_1v1(
    model,
    opp_models: Dict[str, torch.nn.Module],
    vec: AsyncVec1v1Env,
    device: torch.device,
    eval_specs: List[Tuple[int, str, float, float]],
    agent_temp: float = 1.0,
    opp_temp: float = 0.70,
) -> dict:
    """Evaluate policy on a fixed challenging 1v1 suite (mirror pi_BC, v29, fast heuristics)."""
    model.eval()
    num_envs = vec.num_envs
    completed = []
    idx = 0
    total_matches = len(eval_specs)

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

        obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=opp_temp)
        while any(active):
            act_indices = [i for i in range(num_envs) if active[i]]
            batch = collate_tetris_batch([obs_list[i] for i in act_indices])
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
                actions, opp_models, device, opp_temperature=opp_temp, active_mask=active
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
        "eval_wr_aggro": float(np.mean(by_opp.get("heuristic_aggro", [0.0]))),
        "eval_wr_downstack": float(np.mean(by_opp.get("heuristic_downstack", [0.0]))),
        "eval_apm": float(np.mean([c["agent_apm"] for c in completed])),
        "eval_app": float(np.mean([c["agent_app"] for c in completed])),
        "eval_pieces": float(np.mean([c["agent_telemetry"]["pieces"] for c in completed])),
        "eval_holes": float(np.mean([c["agent_telemetry"]["mean_holes"] for c in completed])),
    }


def precompute_ref_logits(obs_list: List[dict], ref_model, device: torch.device, chunk_size: int = 256) -> List[np.ndarray]:
    """Compute frozen pi_BC logits once per rollout buffer for exact KL calculation."""
    ref_model.eval()
    ref_logits_list: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(obs_list), chunk_size):
            chunk = obs_list[start : start + chunk_size]
            batch = collate_tetris_batch(chunk)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = ref_model(**batch)["logits"].cpu().numpy()
            for i, ob in enumerate(chunk):
                k = len(ob["cand_piece"])
                ref_logits_list.append(logits[i, :k].astype(np.float32, copy=True))
    return ref_logits_list


def pad_ref_logits(ref_slice: List[np.ndarray], max_k: int, device: torch.device) -> torch.Tensor:
    out = np.full((len(ref_slice), max_k), -1e9, dtype=np.float32)
    for i, arr in enumerate(ref_slice):
        out[i, : len(arr)] = arr
    return torch.from_numpy(out).to(device, non_blocking=True)


def make_opponent_slots(num_envs: int, algo: str, group_size: int = 4) -> List[str]:
    """50% base_bc, 30% self_play, 20% heuristic (aggro + downstack)."""
    if algo == "grpo":
        assert num_envs % group_size == 0
        n_groups = num_envs // group_size
        n_base = round(n_groups * 0.50)
        n_sp = round(n_groups * 0.30)
        n_heur = n_groups - n_base - n_sp
        n_agg = (n_heur + 1) // 2
        n_ds = n_heur - n_agg
        group_kinds = (
            ["base_bc"] * n_base
            + ["self_play"] * n_sp
            + ["heuristic_aggro"] * n_agg
            + ["heuristic_downstack"] * n_ds
        )
        slots = []
        for g in group_kinds:
            slots.extend([g] * group_size)
        return slots
    else:
        n_base = round(num_envs * 0.50)
        n_sp = round(num_envs * 0.30)
        n_heur = num_envs - n_base - n_sp
        n_agg = (n_heur + 1) // 2
        n_ds = n_heur - n_agg
        return (
            ["base_bc"] * n_base
            + ["self_play"] * n_sp
            + ["heuristic_aggro"] * n_agg
            + ["heuristic_downstack"] * n_ds
        )


def collect_ppo_rollout(
    model: SpatialActorCritic,
    vec: AsyncVec1v1Env,
    obs_list: List[dict],
    opp_kinds: List[str],
    opp_models: Dict[str, torch.nn.Module],
    device: torch.device,
    rollout_steps: int,
    seed_counter: int,
    agent_pps: float,
    opp_temp: float,
    gamma: float,
    gae_lambda: float,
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

    with torch.inference_mode():
        for t in range(rollout_steps):
            buf_obs.append(list(obs_list))
            batch = collate_tetris_batch(obs_list)
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(**batch_gpu)
            logits = out["logits"]
            values = out["value"]
            mask = batch_gpu["cand_mask"]

            probs = torch.softmax(logits.masked_fill(~mask, -1e9), dim=-1)
            actions_t = torch.multinomial(probs, 1).squeeze(-1)
            logp_t, _ = masked_log_prob_entropy(logits, mask, actions_t)

            acts_list = actions_t.cpu().tolist()
            buf_actions[t] = acts_list
            buf_logps[t] = logp_t.cpu().numpy()
            buf_values[t] = values.cpu().numpy()

            next_obs, rews, dones, infos = vec.step_agents(
                acts_list, opp_models, device, opp_temperature=opp_temp
            )
            buf_rewards[t] = rews
            buf_dones[t] = dones.astype(np.float32)

            if dones.any():
                resets = []
                for idx in np.where(dones)[0]:
                    i = int(idx)
                    completed_infos.append(infos[i])
                    ok = opp_kinds[i]
                    o_pps = 4.6 if ok.startswith("heuristic_") else None
                    resets.append((i, seed_counter, ok, agent_pps, o_pps))
                    seed_counter += 1
                new_obs = vec.reset_some(resets, opp_models, device, opp_temperature=opp_temp)
                for idx, ob in new_obs.items():
                    next_obs[idx] = ob
            obs_list = next_obs

        # Bootstrap value on final obs_list
        last_batch = {k: v.to(device, non_blocking=True) for k, v in collate_tetris_batch(obs_list).items()}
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

    # Flatten (T, N) -> (T*N,)
    flat_obs = [buf_obs[t][i] for t in range(rollout_steps) for i in range(num_envs)]
    flat_actions = buf_actions.reshape(-1)
    flat_logps = buf_logps.reshape(-1)
    flat_adv = advantages.reshape(-1)
    flat_ret = returns.reshape(-1)
    flat_val = buf_values.reshape(-1)

    return {
        "obs": flat_obs,
        "actions": flat_actions,
        "old_logps": flat_logps,
        "advantages": flat_adv,
        "returns": flat_ret,
        "old_values": flat_val,
        "completed": completed_infos,
        "next_obs_list": obs_list,
        "seed_counter": seed_counter,
    }


def collect_grpo_rollout(
    model: SpatialActorCritic,
    vec: AsyncVec1v1Env,
    opp_kinds: List[str],
    opp_models: Dict[str, torch.nn.Module],
    device: torch.device,
    group_size: int,
    seed_counter: int,
    agent_pps: float,
    opp_pps_range: Tuple[float, float],
    opp_temp: float,
    rng: random.Random,
):
    """Roll out G identical-seed matches per group and compute critic-free group-relative advantages."""
    model.eval()
    num_envs = vec.num_envs
    num_groups = num_envs // group_size
    specs = []
    for g in range(num_groups):
        shared_seed = seed_counter
        seed_counter += 1
        opp_kind = opp_kinds[g * group_size]
        shared_opp_pps = 4.6 if opp_kind.startswith("heuristic_") else rng.uniform(opp_pps_range[0], opp_pps_range[1])
        for _ in range(group_size):
            specs.append((shared_seed, opp_kind, agent_pps, shared_opp_pps))

    obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=opp_temp)
    active = [True] * num_envs
    ep_obs: List[List[dict]] = [[] for _ in range(num_envs)]
    ep_acts: List[List[int]] = [[] for _ in range(num_envs)]
    ep_logps: List[List[float]] = [[] for _ in range(num_envs)]
    ep_returns = np.zeros(num_envs, dtype=np.float32)
    completed_infos: List[Optional[dict]] = [None] * num_envs

    with torch.inference_mode():
        while any(active):
            act_indices = [i for i in range(num_envs) if active[i]]
            batch = collate_tetris_batch([obs_list[i] for i in act_indices])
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
                actions_full, opp_models, device, opp_temperature=opp_temp, active_mask=active
            )
            for slot in act_indices:
                ep_returns[slot] += rews[slot]
                if dones[slot]:
                    completed_infos[slot] = infos[slot]
                    active[slot] = False
            obs_list = next_obs

    # Compute group-relative advantages per group of G trajectories
    flat_obs: List[dict] = []
    flat_acts: List[int] = []
    flat_logps: List[float] = []
    flat_adv: List[float] = []
    flat_ret: List[float] = []

    nonzero_groups = 0
    for g in range(num_groups):
        sl = slice(g * group_size, (g + 1) * group_size)
        g_rets = ep_returns[sl]
        mean_r = float(np.mean(g_rets))
        std_r = float(np.std(g_rets))
        if std_r > 1e-4:
            nonzero_groups += 1
            g_advs = np.clip((g_rets - mean_r) / (std_r + 1e-6), -4.0, 4.0)
        else:
            g_advs = np.zeros(group_size, dtype=np.float32)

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
        "nonzero_groups": nonzero_groups,
        "num_groups": num_groups,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=["ppo", "grpo"], required=True)
    p.add_argument("--beta", type=float, default=0.08, help="Uniform KL coefficient when --gate-mode none")
    p.add_argument("--gate-mode", choices=["none", "sigmoid", "hard"], default="none",
                   help="Danger-Gated state-dependent KL mode ('none' uses uniform --beta)")
    p.add_argument("--beta-safe", type=float, default=0.50, help="KL weight in safe states (d(s) -> 0)")
    p.add_argument("--beta-danger", type=float, default=0.01, help="KL weight in crisis states (d(s) -> 1)")
    p.add_argument("--gate-h0", type=float, default=14.0, help="Danger gate max-height threshold")
    p.add_argument("--gate-g0", type=float, default=4.0, help="Danger gate pending-garbage threshold")
    p.add_argument("--gate-k0", type=float, default=10.0, help="Danger gate hole-count threshold")
    p.add_argument("--gate-tau-h", type=float, default=1.5, help="Danger gate height sigmoid temperature")
    p.add_argument("--gate-tau-g", type=float, default=1.0, help="Danger gate garbage sigmoid temperature")
    p.add_argument("--gate-tau-k", type=float, default=1.5, help="Danger gate holes sigmoid temperature")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default=None)
    p.add_argument("--output-root", default="runs/rl")
    p.add_argument("--bc-ckpt", default="runs/stage2_bc/best.pt")
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--data-dir", default="data/5han_augmented")
    p.add_argument("--total-steps", type=int, default=163840)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=64, help="Steps per env per PPO update (64*64=4096)")
    p.add_argument("--group-size", type=int, default=4, help="Group size G for KL-GRPO")
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=128)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=None, help="Defaults to 0.002 for beta=0, 0.0 for beta>0")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-step-kl", type=float, default=0.05, help="Early-stop PPO epochs if step KL exceeds this")
    p.add_argument("--critic-warmup", type=int, default=1, help="Number of initial PPO updates updating critic only")
    p.add_argument("--self-play-interval", type=int, default=4, help="Refresh self-play snapshot every N updates")
    p.add_argument("--eval-interval", type=int, default=8, help="Run fixed validation every N updates")
    p.add_argument("--eval-matches", type=int, default=96)
    p.add_argument("--agent-pps", type=float, default=3.5)
    p.add_argument("--opp-pps-min", type=float, default=3.2)
    p.add_argument("--opp-pps-max", type=float, default=3.9)
    p.add_argument("--opp-temp", type=float, default=0.70)
    p.add_argument("--max-pieces", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.ent_coef is None:
        args.ent_coef = 0.002 if (args.gate_mode == "none" and args.beta == 0.0) else 0.0

    gate_kwargs = {
        "h0": args.gate_h0,
        "g0": args.gate_g0,
        "k0": args.gate_k0,
        "tau_h": args.gate_tau_h,
        "tau_g": args.gate_tau_g,
        "tau_k": args.gate_tau_k,
    }
    if args.name:
        run_name = args.name
    elif args.gate_mode == "none":
        run_name = f"{args.algo}_beta{args.beta:g}_seed{args.seed}"
    else:
        run_name = f"dg_{args.algo}_{args.gate_mode}_s{args.beta_safe:g}_d{args.beta_danger:g}_seed{args.seed}"
    out_dir = Path(args.output_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    gate_desc = (
        f"beta={args.beta}"
        if args.gate_mode == "none"
        else f"gate={args.gate_mode}(safe={args.beta_safe},danger={args.beta_danger},h0={args.gate_h0},g0={args.gate_g0},k0={args.gate_k0})"
    )
    print(
        f"[RL] Starting {run_name} | algo={args.algo} {gate_desc} seed={args.seed} "
        f"total_steps={args.total_steps} actor_lr={args.actor_lr} device={device}",
        flush=True,
    )

    # Models: trainable actor-critic, frozen pi_BC reference, frozen pi_base opponent, self-play opponent
    model = SpatialActorCritic.from_bc_checkpoint(args.bc_ckpt, device=device)
    ref_model = load_model(args.bc_ckpt, device=device)
    ref_model.eval()
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)

    base_model = load_model(args.base_ckpt, device=device)
    base_model.eval()
    for p_ in base_model.parameters():
        p_.requires_grad_(False)

    self_play_model = load_model(args.bc_ckpt, device=device)
    self_play_model.eval()
    for p_ in self_play_model.parameters():
        p_.requires_grad_(False)
    self_play_pool = [copy.deepcopy({k: v.cpu() for k, v in self_play_model.state_dict().items()})]

    opp_models = {"base_bc": base_model, "self_play": self_play_model}
    eval_opp_models = {"stage2_bc": ref_model, "base_bc": base_model}

    if args.algo == "ppo":
        optimizer = torch.optim.AdamW(
            [
                {"params": model.policy_parameters(), "lr": args.actor_lr},
                {"params": model.value_parameters(), "lr": args.critic_lr},
            ],
            weight_decay=1e-4,
        )
    else:
        # Critic-free GRPO: only optimize policy parameters
        for p_ in model.value_parameters():
            p_.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.policy_parameters(), lr=args.actor_lr, weight_decay=1e-4)

    val_loader = load_val_loader(args.data_dir, args.split_ref)
    env_kwargs = {
        "max_pieces": args.max_pieces,
        "agent_pps": args.agent_pps,
        "opp_pps_range": (args.opp_pps_min, args.opp_pps_max),
        "attack_shaping": 0.005,
        "cancel_shaping": 0.005,
    }
    vec = AsyncVec1v1Env(num_envs=args.num_envs, num_workers=args.num_workers, env_kwargs=env_kwargs)
    opp_slots = make_opponent_slots(args.num_envs, args.algo, args.group_size)

    # Fixed challenging validation suite (matches evaluate_suite.py protocol):
    # 1/3 vs Stage 2 pi_BC mirror (3.5 vs 3.5), 1/3 vs Stage 1 v29 (3.5 vs 3.6), 1/3 vs fast heuristics (4.8 PPS)
    n_bc = args.eval_matches // 3
    n_base = args.eval_matches // 3
    n_rem = args.eval_matches - n_bc - n_base
    n_agg = n_rem // 2
    n_ds = n_rem - n_agg
    eval_specs: List[Tuple[int, str, float, float]] = []
    es = 90000
    for _ in range(n_bc):
        eval_specs.append((es, "stage2_bc", 3.5, 3.5)); es += 1
    for _ in range(n_base):
        eval_specs.append((es, "base_bc", 3.5, 3.6)); es += 1
    for _ in range(n_agg):
        eval_specs.append((es, "heuristic_aggro", 3.5, 4.8)); es += 1
    for _ in range(n_ds):
        eval_specs.append((es, "heuristic_downstack", 3.5, 4.8)); es += 1

    # Initial Update-0 evaluation (exact Stage 2 BC baseline)
    t_start = time.perf_counter()
    init_off = evaluate_offline_5han(model, ref_model, val_loader, device, gate_kwargs=gate_kwargs)
    init_on = evaluate_online_1v1(model, eval_opp_models, vec, device, eval_specs, agent_temp=1.0, opp_temp=args.opp_temp)
    print(
        f"[Update 000 | steps=0] eval_WR={init_on['eval_win_rate']*100:.1f}% "
        f"(vsBC={init_on['eval_wr_stage2_bc']*100:.1f}% base={init_on['eval_wr_base_bc']*100:.1f}% "
        f"agg={init_on['eval_wr_aggro']*100:.1f}% ds={init_on['eval_wr_downstack']*100:.1f}%) "
        f"| APM={init_on['eval_apm']:.1f} APP={init_on['eval_app']:.3f} | 5han_top1={init_off['val_top1']:.4f} KL_bc={init_off['val_kl_bc']:.4f}",
        flush=True,
    )

    seed_counter = args.seed * 100000 + 1
    obs_list = None
    if args.algo == "ppo":
        specs = [
            (seed_counter + i, opp_slots[i], args.agent_pps, 4.6 if opp_slots[i].startswith("heuristic_") else None)
            for i in range(args.num_envs)
        ]
        seed_counter += args.num_envs
        obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=args.opp_temp)

    history = [
        {
            "update": 0,
            "total_steps": 0,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            **init_off,
            **init_on,
        }
    ]
    total_steps = 0
    update = 0
    best_score = -1e9
    best_meta = {}

    try:
        while total_steps < args.total_steps:
            update += 1
            t_u0 = time.perf_counter()

            # 1. Collect on-policy rollout
            if args.algo == "ppo":
                roll = collect_ppo_rollout(
                    model, vec, obs_list, opp_slots, opp_models, device,
                    args.rollout_steps, seed_counter, args.agent_pps, args.opp_temp,
                    args.gamma, args.gae_lambda,
                )
                obs_list = roll["next_obs_list"]
                seed_counter = roll["seed_counter"]
            else:
                roll = collect_grpo_rollout(
                    model, vec, opp_slots, opp_models, device,
                    args.group_size, seed_counter, args.agent_pps,
                    (args.opp_pps_min, args.opp_pps_max), args.opp_temp, rng,
                )
                seed_counter = roll["seed_counter"]

            n_samples = len(roll["obs"])
            if n_samples < 32:
                continue
            total_steps += n_samples
            t_roll = time.perf_counter() - t_u0

            # 2. Precompute frozen pi_BC reference logits once
            ref_logits_list = precompute_ref_logits(roll["obs"], ref_model, device)

            # 3. Prepare arrays & normalize advantages (PPO normalizes globally; GRPO already normalized per-group)
            actions_np = roll["actions"]
            old_logps_np = roll["old_logps"]
            returns_np = roll["returns"]
            adv_np = roll["advantages"].copy()
            if args.algo == "ppo":
                adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

            # Explained variance for PPO critic diagnostics
            ev = 0.0
            if args.algo == "ppo":
                var_y = float(np.var(returns_np))
                ev = 1.0 - float(np.var(returns_np - roll["old_values"])) / (var_y + 1e-8) if var_y > 1e-8 else 0.0

            # Linear LR annealing
            frac = max(0.1, 1.0 - total_steps / max(1, args.total_steps * 1.05))
            if args.algo == "ppo":
                optimizer.param_groups[0]["lr"] = args.actor_lr * frac
                optimizer.param_groups[1]["lr"] = args.critic_lr * frac
            else:
                optimizer.param_groups[0]["lr"] = args.actor_lr * frac

            # 4. On-policy clipped update epochs
            critic_only = (args.algo == "ppo" and update <= args.critic_warmup)
            model.detach_value_backbone = critic_only
            model.train()

            pg_losses, vf_losses, kl_bcs, entropies, step_kls, clip_fracs = [], [], [], [], [], []
            kl_safes, kl_dangers, danger_fracs, beta_effs = [], [], [], []
            epochs_done = 0

            for ep in range(args.ppo_epochs):
                perm = np.random.permutation(n_samples)
                ep_step_kls = []
                for start in range(0, n_samples, args.minibatch_size):
                    mb_idx = perm[start : start + args.minibatch_size]
                    if len(mb_idx) < 8:
                        continue
                    mb_obs = [roll["obs"][i] for i in mb_idx]
                    batch = collate_tetris_batch(mb_obs)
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
                    danger_fracs.append(kl_diag["danger_frac"])
                    beta_effs.append(kl_diag["beta_eff"])
                    entropies.append(float(ent.mean().item()))
                    step_kls.append(approx_kl)
                    clip_fracs.append(clip_f)

                epochs_done = ep + 1
                if not critic_only and ep_step_kls and np.mean(ep_step_kls) > args.target_step_kl:
                    break

            model.detach_value_backbone = False
            t_upd = time.perf_counter() - t_u0 - t_roll

            # 5. Periodically refresh self-play pool (keep up to 4 historical snapshots)
            if update % args.self_play_interval == 0:
                snap = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if not k.startswith("value_head.")
                }
                self_play_pool.append(snap)
                if len(self_play_pool) > 4:
                    self_play_pool.pop(0)
            chosen_sp = rng.choice(self_play_pool)
            self_play_model.load_state_dict(chosen_sp)
            self_play_model.eval()

            comp = roll["completed"]
            train_wr = float(np.mean([c["win"] for c in comp])) if comp else 0.5
            train_apm = float(np.mean([c["agent_apm"] for c in comp])) if comp else 0.0
            train_app = float(np.mean([c["agent_app"] for c in comp])) if comp else 0.0

            log_row = {
                "update": update,
                "total_steps": total_steps,
                "rollout_samples": n_samples,
                "completed_matches": len(comp),
                "train_win_rate": train_wr,
                "train_apm": train_apm,
                "train_app": train_app,
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
                "train_kl_bc": float(np.mean(kl_bcs)) if kl_bcs else 0.0,
                "train_kl_safe": float(np.mean(kl_safes)) if kl_safes else 0.0,
                "train_kl_danger": float(np.mean(kl_dangers)) if kl_dangers else 0.0,
                "train_danger_frac": float(np.mean(danger_fracs)) if danger_fracs else 0.0,
                "train_beta_eff": float(np.mean(beta_effs)) if beta_effs else 0.0,
                "entropy": float(np.mean(entropies)) if entropies else 0.0,
                "step_kl": float(np.mean(step_kls)) if step_kls else 0.0,
                "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "explained_var": ev,
                "epochs_done": epochs_done,
                "roll_sec": round(t_roll, 2),
                "upd_sec": round(t_upd, 2),
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }

            export_cfg = {
                "name": run_name,
                "algo": args.algo,
                "beta": args.beta,
                "gate_mode": args.gate_mode,
                "beta_safe": args.beta_safe,
                "beta_danger": args.beta_danger,
                **gate_kwargs,
                "seed": args.seed,
            }

            do_eval = (update % args.eval_interval == 0) or (total_steps >= args.total_steps)
            if do_eval:
                off_m = evaluate_offline_5han(model, ref_model, val_loader, device, gate_kwargs=gate_kwargs)
                on_m = evaluate_online_1v1(
                    model, eval_opp_models, vec, device, eval_specs,
                    agent_temp=1.0, opp_temp=args.opp_temp,
                )
                log_row.update(off_m)
                log_row.update(on_m)
                # Re-reset PPO live envs cleanly after using vec for eval
                if args.algo == "ppo" and total_steps < args.total_steps:
                    specs = [
                        (seed_counter + i, opp_slots[i], args.agent_pps, 4.6 if opp_slots[i].startswith("heuristic_") else None)
                        for i in range(args.num_envs)
                    ]
                    seed_counter += args.num_envs
                    obs_list = vec.reset_all(specs, opp_models, device, opp_temperature=args.opp_temp)

                # Save best checkpoint by RL objective proxy
                if args.gate_mode == "none":
                    score = on_m["eval_win_rate"] - 0.1 * args.beta * off_m["val_kl_bc"]
                else:
                    score = (
                        on_m["eval_win_rate"]
                        - 0.1 * args.beta_safe * off_m["val_kl_safe"]
                        - 0.1 * args.beta_danger * off_m["val_kl_danger"]
                    )
                if score > best_score:
                    best_score = score
                    best_meta = dict(log_row)
                    ckpt = model.export_policy_checkpoint(config=export_cfg, meta=best_meta)
                    torch.save(ckpt, out_dir / "best.pt")

                print(
                    f"[Update {update:03d} | steps={total_steps:6d}] "
                    f"({t_roll:.1f}s+{t_upd:.1f}s) trWR={train_wr*100:.1f}% kl={log_row['train_kl_bc']:.4f} "
                    f"(safe={log_row['train_kl_safe']:.4f}/dng={log_row['train_kl_danger']:.4f}) ev={ev:.2f} | "
                    f"EVAL WR={on_m['eval_win_rate']*100:.1f}% (vsBC={on_m['eval_wr_stage2_bc']*100:.1f}% base={on_m['eval_wr_base_bc']*100:.1f}%) "
                    f"APM={on_m['eval_apm']:.1f} APP={on_m['eval_app']:.3f} | "
                    f"5han_top1={off_m['val_top1']:.4f} KL_s/d={off_m['val_kl_safe']:.4f}/{off_m['val_kl_danger']:.4f}",
                    flush=True,
                )
            else:
                print(
                    f"[Update {update:03d} | steps={total_steps:6d}] "
                    f"({t_roll:.1f}s+{t_upd:.1f}s) matches={len(comp):2d} trWR={train_wr*100:.1f}% "
                    f"APM={train_apm:.1f} APP={train_app:.3f} kl_bc={log_row['train_kl_bc']:.4f} "
                    f"(s={log_row['train_kl_safe']:.3f}/d={log_row['train_kl_danger']:.3f}, d%={log_row['train_danger_frac']*100:.0f}%) "
                    f"ent={log_row['entropy']:.3f} clip={log_row['clip_frac']:.3f} ev={ev:.2f}",
                    flush=True,
                )

            history.append(log_row)
            # Persist history & latest checkpoint incrementally
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Always save final checkpoint at target steps
        final_meta = dict(history[-1])
        final_export_cfg = {
            "name": run_name,
            "algo": args.algo,
            "beta": args.beta,
            "gate_mode": args.gate_mode,
            "beta_safe": args.beta_safe,
            "beta_danger": args.beta_danger,
            **gate_kwargs,
            "seed": args.seed,
        }
        final_ckpt = model.export_policy_checkpoint(config=final_export_cfg, meta=final_meta)
        torch.save(final_ckpt, out_dir / "last.pt")
        if not (out_dir / "best.pt").exists():
            torch.save(final_ckpt, out_dir / "best.pt")
        (out_dir / "config.json").write_text(
            json.dumps({"player": "5han", "model_type": "v3", "name": run_name, **vars(args)}, indent=2),
            encoding="utf-8",
        )
        print(
            f"[RL] Finished {run_name} in {time.perf_counter()-t_start:.1f}s | "
            f"Final eval_WR={final_meta.get('eval_win_rate', 0)*100:.1f}% "
            f"val_top1={final_meta.get('val_top1', 0):.4f} val_kl_bc={final_meta.get('val_kl_bc', 0):.4f}",
            flush=True,
        )
    finally:
        vec.close()


if __name__ == "__main__":
    main()
