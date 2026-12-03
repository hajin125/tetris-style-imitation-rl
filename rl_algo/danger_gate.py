"""State-dependent Danger-Gated KL regularization for Danger-Gated KL-PPO / KL-GRPO.

Computes a board danger score d(s_t) in [0, 1] directly from schema-v3 observation tensors
(board occupancy -> max_height & holes, incoming_garbage -> pending attack lines), and maps
beta(s_t) on a log-linear (geometric) scale so it transitions cleanly across orders of magnitude:
    beta(s_t) = beta_safe^(1 - d(s_t)) * beta_danger^d(s_t)   (for beta_safe, beta_danger > 0)

Safe states keep beta(s_t) high (preserving target player's openers, wells, and spin style);
crisis states relax beta(s_t) low (letting RL learn downstacking, canceling, and survival).
"""
import math
from typing import Dict, Tuple
import torch


def extract_board_danger_stats(
    board: torch.Tensor,
    incoming_garbage: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (max_height, holes, pending_garbage) from batched GPU obs tensors.

    Args:
        board: Float tensor of shape [B, 1, 40, 10] (0/1 occupancy, row 0 = bottom).
        incoming_garbage: Float tensor of shape [B, 2] where col 0 = pending / 40.0.
    Returns:
        max_height: [B] float tensor in [0, 40]
        holes: [B] float tensor (covered empty cells)
        pending_garbage: [B] float tensor (incoming lines)
    """
    occ = board[:, 0] > 0.5  # [B, 40, 10]
    row_nums = torch.arange(1, 41, device=board.device, dtype=torch.float32)[None, :, None]
    max_height = (occ.float() * row_nums).amax(dim=(1, 2))

    # Covered empty cells: at least one occupied cell strictly above in the same column
    above_cum = occ.flip(1).cumsum(dim=1).flip(1) > 0
    holes = (above_cum & (~occ)).float().sum(dim=(1, 2))

    pending_garbage = (incoming_garbage[:, 0] * 40.0).clamp_min(0.0)
    return max_height, holes, pending_garbage


def compute_danger_score(
    board: torch.Tensor,
    incoming_garbage: torch.Tensor,
    mode: str = "sigmoid",
    h0: float = 14.0,
    g0: float = 4.0,
    k0: float = 10.0,
    tau_h: float = 1.5,
    tau_g: float = 1.0,
    tau_k: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute per-state danger score d(s_t) in [0, 1].

    Default thresholds (h0=14, g0=4, k0=10) are calibrated to the ~85th-92nd percentiles of
    real 5han League states so ~65% of calm human gameplay (openers, T-spin overhangs, normal
    4-line cheese) stays style-locked while crisis states and BC OOD drift relax KL.

    Modes:
      - 'sigmoid': smooth max of sigmoid activations on (max_height, incoming_garbage, holes)
      - 'hard': binary indicator (max_height >= h0) | (incoming_garbage >= g0) | (holes >= k0)
    """
    max_h, holes, pending = extract_board_danger_stats(board, incoming_garbage)
    if mode == "hard":
        danger = ((max_h >= h0) | (pending >= g0) | (holes >= k0)).float()
    elif mode == "sigmoid":
        dh = torch.sigmoid((max_h - h0) / max(1e-6, tau_h))
        dg = torch.sigmoid((pending - g0) / max(1e-6, tau_g))
        dk = torch.sigmoid((holes - k0) / max(1e-6, tau_k))
        # Smooth noisy-OR / max: taking max avoids false triggers when all 3 are low
        danger = torch.maximum(torch.maximum(dh, dg), dk)
    else:
        raise ValueError(f"Unsupported danger gate mode: {mode}")

    stats = {
        "max_height": max_h,
        "holes": holes,
        "pending_garbage": pending,
        "danger": danger,
    }
    return danger, stats


def interpolate_beta(
    danger: torch.Tensor,
    beta_safe: float,
    beta_danger: float,
) -> torch.Tensor:
    """Log-linear (geometric) interpolation across orders of magnitude when both betas > 0."""
    if beta_safe > 0.0 and beta_danger > 0.0:
        log_b = (1.0 - danger) * math.log(beta_safe) + danger * math.log(beta_danger)
        return torch.exp(log_b)
    return float(beta_safe) * (1.0 - danger) + float(beta_danger) * danger


def compute_state_beta(
    board: torch.Tensor,
    incoming_garbage: torch.Tensor,
    beta_safe: float,
    beta_danger: float,
    mode: str = "sigmoid",
    h0: float = 14.0,
    g0: float = 4.0,
    k0: float = 10.0,
    tau_h: float = 1.5,
    tau_g: float = 1.0,
    tau_k: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return per-state beta(s_t) tensor [B] and diagnostic danger stats."""
    danger, stats = compute_danger_score(
        board, incoming_garbage, mode=mode, h0=h0, g0=g0, k0=k0,
        tau_h=tau_h, tau_g=tau_g, tau_k=tau_k,
    )
    beta_vec = interpolate_beta(danger, beta_safe, beta_danger)
    stats["beta"] = beta_vec
    return beta_vec, stats
