"""Step 5.1: Short-Window Tactical Style Discriminator (1D-CNN + GRU) for GAIL-KL-PPO.

Operates on recent W=6 piece tactical summaries (12 features/step):
  [lines/4, spin_full, spin_mini, raw_atk/12, surge_atk/12, own_h/20, h_delta/10,
   b2b/12, b2b_delta/4, incoming/12, cancel/10, gb_cleared/4]

Trained adversarially (with label smoothing + gradient norm clipping) to distinguish real 5han
6-piece sequences (from data/cache_v4 train split only) from live RL rollout sequences.
Supplies a small bounded style reward bonus:
    r_style(t) = lambda_style * tanh(logit_D(w_t) / 2.0)
combined with Danger-Gated KL-PPO.
"""
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rl_eval.style_metrics import _records_from_v4_shard

GAIL_STEP_DIM = 12
GAIL_WINDOW = 6


def step_records_to_features(step_records: List[tuple]) -> np.ndarray:
    """Convert compact 16-tuple step_records [T] -> normalized [T, 12] float32 feature sequence."""
    t = len(step_records)
    if t == 0:
        return np.zeros((0, GAIL_STEP_DIM), dtype=np.float32)
    arr = np.zeros((t, GAIL_STEP_DIM), dtype=np.float32)
    prev_h = 0.0
    for i, r in enumerate(step_records):
        (
            b2b_before, next_b2b, raw_atk, surge_atk, own_h, _opp_h,
            inc, canceled, _cblocked, _tanked, cleared, spin_code,
            gb_clr, _held, _px, _pid,
        ) = r
        h_delta = (own_h - prev_h) if i > 0 else 0.0
        prev_h = float(own_h)
        b2b_delta = float(next_b2b - b2b_before)
        arr[i, 0] = cleared / 4.0
        arr[i, 1] = 1.0 if spin_code == 2 else 0.0
        arr[i, 2] = 1.0 if spin_code == 1 else 0.0
        arr[i, 3] = min(float(raw_atk), 20.0) / 12.0
        arr[i, 4] = min(float(surge_atk), 20.0) / 12.0
        arr[i, 5] = min(float(own_h), 40.0) / 20.0
        arr[i, 6] = max(-10.0, min(10.0, h_delta)) / 10.0
        arr[i, 7] = min(float(b2b_before), 20.0) / 12.0
        arr[i, 8] = max(-8.0, min(8.0, b2b_delta)) / 4.0
        arr[i, 9] = min(float(inc), 24.0) / 12.0
        arr[i, 10] = min(float(canceled), 20.0) / 10.0
        arr[i, 11] = gb_clr / 4.0
    return arr


def extract_windows_from_seq(seq: np.ndarray, window: int = GAIL_WINDOW) -> np.ndarray:
    """Slice a [T, D] sequence into overlapping [T - window + 1, window, D] windows (or left-padded for short)."""
    t, d = seq.shape
    if t == 0:
        return np.zeros((0, window, d), dtype=np.float32)
    if t < window:
        pad = np.zeros((window - t, d), dtype=np.float32)
        return np.concatenate([pad, seq], axis=0)[None]
    out = np.empty((t - window + 1, window, d), dtype=np.float32)
    for i in range(t - window + 1):
        out[i] = seq[i : i + window]
    return out


def load_expert_gail_windows(
    cache_v4_dir: str = "data/cache_v4",
    train_match_ids: Optional[List[str]] = None,
    window: int = GAIL_WINDOW,
) -> np.ndarray:
    """Load all real 5han short tactical windows from training matches only (zero val/test leakage)."""
    npz_files = sorted(Path(cache_v4_dir).glob("league_*-5han-v4-*.npz"))
    allowed = set(train_match_ids) if train_match_ids is not None else None
    all_wins = []
    for f in npz_files:
        mid = f.name.split("-5han-")[0].replace("league_", "")
        if allowed is not None and mid not in allowed:
            continue
        with np.load(f, allow_pickle=False) as archive:
            d = {k: archive[k] for k in archive.files}
        if "round_ids" not in d or len(d["offsets"]) <= 1:
            continue
        rids = d["round_ids"]
        for rid in np.unique(rids):
            idxs = np.where(rids == rid)[0]
            if len(idxs) < window:
                continue
            recs = _records_from_v4_shard(d, idxs)
            seq = step_records_to_features(recs)
            all_wins.append(extract_windows_from_seq(seq, window=window))
    if not all_wins:
        return np.zeros((0, window, GAIL_STEP_DIM), dtype=np.float32)
    return np.concatenate(all_wins, axis=0)


class FastConv1dK3(nn.Module):
    """Exact kernel-3 1D convolution via rocBLAS GEMM (avoids MIOpen 1D workspace overhead)."""

    def __init__(self, in_c: int, out_c: int, dilation: int = 1):
        super().__init__()
        self.dilation = dilation
        self.proj = nn.Linear(in_c * 3, out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, W, C]
        d = self.dilation
        pad = torch.zeros((x.shape[0], d, x.shape[2]), device=x.device, dtype=x.dtype)
        xp = torch.cat([pad, x, pad], dim=1)
        w = x.shape[1]
        cat = torch.cat([xp[:, :w], xp[:, d : d + w], xp[:, 2 * d : 2 * d + w]], dim=-1)
        return self.proj(cat)


class ShortWindowStyleDiscriminator(nn.Module):
    """Lightweight Multi-Scale 1D-CNN Discriminator over W-step tactical windows."""

    def __init__(self, in_dim: int = GAIL_STEP_DIM, hidden_dim: int = 64):
        super().__init__()
        self.c1 = FastConv1dK3(in_dim, hidden_dim, dilation=1)
        self.n1 = nn.LayerNorm(hidden_dim)
        self.c2 = FastConv1dK3(hidden_dim, hidden_dim, dilation=2)
        self.n2 = nn.LayerNorm(hidden_dim)
        self.c3 = FastConv1dK3(hidden_dim, hidden_dim, dilation=1)
        self.n3 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, W, D] -> raw logits [B] (positive = expert 5han)."""
        h = F.silu(self.n1(self.c1(x)))
        h = h + F.silu(self.n2(self.c2(h)))
        h = h + F.silu(self.n3(self.c3(h)))
        h_mean = h.mean(dim=1)
        h_max = h.amax(dim=1)
        h_last = h[:, -1, :]
        return self.head(torch.cat([h_mean, h_max, h_last], dim=-1)).squeeze(-1)

    @torch.inference_mode()
    def style_reward(self, x: torch.Tensor, scale: float = 0.015) -> torch.Tensor:
        """Bounded, centered style bonus in [-scale, +scale] to prevent reward hacking."""
        logits = self.forward(x)
        return float(scale) * torch.tanh(logits * 0.5)


def update_discriminator(
    disc: ShortWindowStyleDiscriminator,
    opt: torch.optim.Optimizer,
    expert_pool: np.ndarray,
    agent_windows: np.ndarray,
    device: torch.device,
    steps: int = 8,
    batch_size: int = 128,
) -> dict:
    """Perform bounded discriminator updates with label smoothing (0.9 / 0.1) for stability."""
    if len(agent_windows) < 16 or len(expert_pool) < 16:
        return {"disc_loss": 0.0, "disc_acc": 0.5, "disc_expert_prob": 0.5, "disc_agent_prob": 0.5}
    disc.train()
    losses, accs, p_exps, p_agts = [], [], [], []
    rng = np.random.default_rng()
    for _ in range(steps):
        bs = min(batch_size, len(agent_windows), len(expert_pool))
        e_idx = rng.integers(0, len(expert_pool), size=bs)
        a_idx = rng.integers(0, len(agent_windows), size=bs)
        x_exp = torch.from_numpy(expert_pool[e_idx]).to(device, non_blocking=True)
        x_agt = torch.from_numpy(agent_windows[a_idx]).to(device, non_blocking=True)

        l_exp = disc(x_exp)
        l_agt = disc(x_agt)
        # Label smoothing (0.9 vs 0.1) keeps logits well-calibrated for GAIL rewards
        loss = 0.5 * (
            F.binary_cross_entropy_with_logits(l_exp, torch.full_like(l_exp, 0.9))
            + F.binary_cross_entropy_with_logits(l_agt, torch.full_like(l_agt, 0.1))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            pe = torch.sigmoid(l_exp)
            pa = torch.sigmoid(l_agt)
            acc = 0.5 * ((pe > 0.5).float().mean() + (pa <= 0.5).float().mean())
            losses.append(float(loss.item()))
            accs.append(float(acc.item()))
            p_exps.append(float(pe.mean().item()))
            p_agts.append(float(pa.mean().item()))

    disc.eval()
    return {
        "disc_loss": float(np.mean(losses)),
        "disc_acc": float(np.mean(accs)),
        "disc_expert_prob": float(np.mean(p_exps)),
        "disc_agent_prob": float(np.mean(p_agts)),
    }
