"""Multiprocessing Vectorized TETR.IO 1v1 Environment with batched GPU neural opponent support.

Each worker process owns a shard of Tetrio1v1Env instances and executes CPU bitboard MoveGen
in parallel, while the main process runs batched GPU inference on RX 7900 GRE for both
the training agent and any neural opponents (Stage 1 pi_base, Self-Play, evaluation opponent).
"""
import multiprocessing as mp
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from v4_features import collate_v4_batch as collate_tetris_batch
from .tetrio_1v1 import Tetrio1v1Env


def _worker_loop(conn, env_kwargs: dict, num_local: int):
    envs = [Tetrio1v1Env(**env_kwargs) for _ in range(num_local)]
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            elif cmd == "reset_all":
                # payload: list of (seed, opp_kind, agent_pps, opp_pps)
                results = []
                for env, (seed, opp_kind, a_pps, o_pps) in zip(envs, payload):
                    obs, turn, info = env.reset(seed=seed, opp_kind=opp_kind, agent_pps=a_pps, opp_pps=o_pps)
                    results.append((obs, turn, env.done, info))
                conn.send(results)
            elif cmd == "reset_some":
                # payload: list of (local_idx, seed, opp_kind, agent_pps, opp_pps)
                results = []
                for idx, seed, opp_kind, a_pps, o_pps in payload:
                    obs, turn, info = envs[idx].reset(seed=seed, opp_kind=opp_kind, agent_pps=a_pps, opp_pps=o_pps)
                    results.append((idx, obs, turn, envs[idx].done, info))
                conn.send(results)
            elif cmd == "step_some":
                # payload: list of (local_idx, action_idx)
                results = []
                for idx, action_idx in payload:
                    obs, rew, done, turn, info = envs[idx].step_turn(action_idx)
                    results.append((idx, obs, rew, done, turn, info))
                conn.send(results)
            else:
                raise ValueError(f"Unknown command: {cmd}")
    finally:
        conn.close()


class AsyncVec1v1Env:
    """Vectorized 1v1 env across `num_workers` processes (`num_envs` total parallel matches).

    Handles neural opponent turns automatically in batched GPU passes inside `step_agents()`
    so callers only ever see agent decisions (`turn == 0`)!
    """

    def __init__(
        self,
        num_envs: int = 16,
        num_workers: int = 8,
        env_kwargs: Optional[dict] = None,
    ):
        self.num_envs = num_envs
        self.num_workers = min(num_workers, num_envs)
        self.env_kwargs = dict(env_kwargs or {})

        # Partition num_envs across workers
        base = num_envs // self.num_workers
        rem = num_envs % self.num_workers
        self.worker_sizes = [base + (1 if i < rem else 0) for i in range(self.num_workers)]
        self.env_to_worker: List[Tuple[int, int]] = []
        for w, sz in enumerate(self.worker_sizes):
            for local_i in range(sz):
                self.env_to_worker.append((w, local_i))

        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for w, sz in enumerate(self.worker_sizes):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child_conn, self.env_kwargs, sz), daemon=True)
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

        self._obs: List[Optional[dict]] = [None] * num_envs
        self._turn: List[int] = [0] * num_envs
        self._done: List[bool] = [True] * num_envs
        self._opp_kind: List[str] = ["base_bc"] * num_envs
        self.last_step_records: Dict[int, tuple] = {}
        self._closed = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        for conn in self.conns:
            try:
                conn.send(("close", None))
                conn.close()
            except OSError:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()

    def _step_indices(self, env_actions: List[Tuple[int, int]]):
        by_worker: Dict[int, List[Tuple[int, int]]] = {}
        global_map: Dict[Tuple[int, int], int] = {}
        for g_idx, act in env_actions:
            w, l_idx = self.env_to_worker[g_idx]
            by_worker.setdefault(w, []).append((l_idx, int(act)))
            global_map[(w, l_idx)] = g_idx
        for w, batch in by_worker.items():
            self.conns[w].send(("step_some", batch))
        outputs = {}
        for w in by_worker:
            for l_idx, obs, rew, done, turn, info in self.conns[w].recv():
                g_idx = global_map[(w, l_idx)]
                self._obs[g_idx] = obs
                self._done[g_idx] = done
                self._turn[g_idx] = turn
                outputs[g_idx] = (obs, rew, done, turn, info)
        return outputs

    def reset_all(
        self,
        specs: List[Tuple[int, str, Optional[float], Optional[float]]],
        opp_models: Dict[str, torch.nn.Module],
        device: torch.device,
        opp_temperature: float = 0.85,
    ) -> List[dict]:
        """Reset all envs and advance any initial opponent turns until every env is at agent turn 0."""
        assert len(specs) == self.num_envs
        offset = 0
        for w, sz in enumerate(self.worker_sizes):
            chunk = specs[offset : offset + sz]
            for i, (_, ok, _, _) in enumerate(chunk):
                self._opp_kind[offset + i] = ok
            self.conns[w].send(("reset_all", chunk))
            offset += sz

        offset = 0
        for w, sz in enumerate(self.worker_sizes):
            for i, (obs, turn, done, info) in enumerate(self.conns[w].recv()):
                g_idx = offset + i
                self._obs[g_idx] = obs
                self._turn[g_idx] = turn
                self._done[g_idx] = done
            offset += sz

        # Advance any initial opponent turns (rare since agent starts at t=0.0, opp at t=0.001)
        self._resolve_neural_opponent_turns(opp_models, device, opp_temperature)
        return list(self._obs)

    def reset_some(
        self,
        specs: List[Tuple[int, int, str, Optional[float], Optional[float]]],
        opp_models: Dict[str, torch.nn.Module],
        device: torch.device,
        opp_temperature: float = 0.85,
    ) -> Dict[int, dict]:
        """Reset specified global env indices: list of (g_idx, seed, opp_kind, agent_pps, opp_pps)."""
        by_worker: Dict[int, List[tuple]] = {}
        global_map: Dict[Tuple[int, int], int] = {}
        for g_idx, seed, ok, a_pps, o_pps in specs:
            w, l_idx = self.env_to_worker[g_idx]
            self._opp_kind[g_idx] = ok
            by_worker.setdefault(w, []).append((l_idx, seed, ok, a_pps, o_pps))
            global_map[(w, l_idx)] = g_idx

        for w, chunk in by_worker.items():
            self.conns[w].send(("reset_some", chunk))
        for w in by_worker:
            for l_idx, obs, turn, done, info in self.conns[w].recv():
                g_idx = global_map[(w, l_idx)]
                self._obs[g_idx] = obs
                self._turn[g_idx] = turn
                self._done[g_idx] = done

        self._resolve_neural_opponent_turns(opp_models, device, opp_temperature)
        return {g_idx: self._obs[g_idx] for g_idx, *_ in specs}

    @torch.inference_mode()
    def _resolve_neural_opponent_turns(
        self,
        opp_models: Dict[str, torch.nn.Module],
        device: torch.device,
        opp_temperature: float = 0.85,
        reward_accum: Optional[np.ndarray] = None,
        done_infos: Optional[Dict[int, dict]] = None,
        greedy_opp: bool = False,
    ):
        """Loop batched GPU forward passes for any envs waiting on a neural opponent turn."""
        while True:
            # Group active envs currently at turn == 1 by opponent model key
            by_model: Dict[str, List[int]] = {}
            for g_idx in range(self.num_envs):
                if not self._done[g_idx] and self._turn[g_idx] == 1:
                    by_model.setdefault(self._opp_kind[g_idx], []).append(g_idx)
            if not by_model:
                break

            env_actions: List[Tuple[int, int]] = []
            for key, g_indices in by_model.items():
                model = opp_models[key]
                batch = collate_tetris_batch([self._obs[i] for i in g_indices])
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                logits = model(**batch)["logits"]
                t_opp = (
                    opp_temperature.get(key, 0.70)
                    if isinstance(opp_temperature, dict)
                    else float(opp_temperature)
                )
                if greedy_opp or t_opp <= 0:
                    acts = logits.argmax(dim=-1).cpu().tolist()
                else:
                    probs = torch.softmax(logits / t_opp, dim=-1)
                    acts = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()
                for g_idx, act in zip(g_indices, acts):
                    env_actions.append((g_idx, act))

            outputs = self._step_indices(env_actions)
            for g_idx, (obs, rew, done, turn, info) in outputs.items():
                if reward_accum is not None:
                    reward_accum[g_idx] += rew
                if done and done_infos is not None:
                    done_infos[g_idx] = info

    def step_agents(
        self,
        actions: List[int],
        opp_models: Dict[str, torch.nn.Module],
        device: torch.device,
        opp_temperature: float = 0.85,
        greedy_opp: bool = False,
        active_mask: Optional[List[bool]] = None,
    ) -> Tuple[List[Optional[dict]], np.ndarray, np.ndarray, Dict[int, dict]]:
        """Step all active envs (currently at agent turn 0) and auto-resolve all opponent turns.

        Returns:
            (next_obs_list, rewards[N], dones[N], done_infos{env_idx: info})
        """
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        done_infos: Dict[int, dict] = {}
        env_actions = []
        for g_idx in range(self.num_envs):
            if active_mask is not None and not active_mask[g_idx]:
                continue
            if self._done[g_idx]:
                continue
            assert self._turn[g_idx] == 0, f"Env {g_idx} expected turn 0, got {self._turn[g_idx]}"
            env_actions.append((g_idx, int(actions[g_idx])))

        if env_actions:
            self.last_step_records = {}
            outputs = self._step_indices(env_actions)
            for g_idx, (obs, rew, done, turn, info) in outputs.items():
                rewards[g_idx] += rew
                if info and "last_step_rec" in info:
                    self.last_step_records[g_idx] = info["last_step_rec"]
                if done:
                    done_infos[g_idx] = info

        self._resolve_neural_opponent_turns(
            opp_models, device, opp_temperature=opp_temperature,
            reward_accum=rewards, done_infos=done_infos, greedy_opp=greedy_opp,
        )
        dones = np.asarray(self._done, dtype=bool)
        return list(self._obs), rewards, dones, done_infos
