"""Stage 2 BC v4: High-Fidelity 5han Imitation Trainer (SpatialAfterstateV5).

Supports:
  1. Universal Season 2 X+ Pretraining (--include-train-opponents: 232k train-match-only moves, 0 Val/Test leakage)
  2. Pretrained v29/v4/v5_hybrid initialization OR wider/deeper scratch training (--from-scratch)
  3. Auxiliary Hold-Margin BCE loss (directly attacking the 56.8% Hold-vs-No-Hold error mode)
  4. Auxiliary Round-Win Value BCE loss (multi-task regularization + ready-made RL critic head)
  5. Continuous Model EMA (decay=0.997) with per-epoch best-of-(raw, EMA) checkpointing
  6. Multi-Model Teacher Ensemble Knowledge Distillation (--teacher-ckpts) into a single fast Student
  7. Built-in Held-Out 4-Phase + Hold/Spin accuracy diagnostics at completion.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from inference import load_model
from models.spatial_policy_v5 import SpatialAfterstateV5
from rl_algo.actor_critic import exact_categorical_kl
from rl_eval.diagnose_4phase import build_or_load_test_phase_meta, build_phase_masks, evaluate_model_4phase
from split_protocol import read_split_reference
from v4_features import CachedReplayDatasetV4, FEATURE_SCHEMA_V4, collate_v4_batch, split_v4_with_reference


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_bc_detailed(model, loader, device) -> dict:
    """Evaluate Top-1/2/3/5, NLL, Hold-Decision Acc, Spin Acc, and Aux Value Acc."""
    model.eval()
    tot = r1 = r2 = r3 = r5 = 0
    nll_sum = 0.0
    hold_tot = hold_ok = 0
    spin_tot = spin_ok = 0
    val_tot = val_ok = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        r_win = batch.pop("round_win", None)
        for mk in ("piece_idx", "has_board_garbage", "round_steps_left"):
            batch.pop(mk, None)
        out = model(**batch)
        logits = out["logits"]
        mask = batch["cand_mask"]
        masked = logits.masked_fill(~mask, -1e9)
        log_p = F.log_softmax(masked, dim=-1)
        nll_sum += F.nll_loss(log_p, target, reduction="sum").item()

        ranks = masked.argsort(dim=-1, descending=True)
        pred = ranks[:, 0]
        hit = pred == target
        bsz = target.numel()
        tot += bsz
        r1 += hit.sum().item()
        r2 += (ranks[:, : min(2, ranks.shape[1])] == target[:, None]).any(-1).sum().item()
        r3 += (ranks[:, : min(3, ranks.shape[1])] == target[:, None]).any(-1).sum().item()
        r5 += (ranks[:, : min(5, ranks.shape[1])] == target[:, None]).any(-1).sum().item()

        bi = torch.arange(bsz, device=device)
        hu = batch["cand_hold_used"][..., 0] >= 0.5
        has_both = (mask & hu).any(dim=-1) & (mask & (~hu)).any(dim=-1)
        if has_both.any():
            gt_h = hu[bi, target][has_both]
            pr_h = hu[bi, pred][has_both]
            hold_tot += int(has_both.sum().item())
            hold_ok += int((gt_h == pr_h).sum().item())

        gt_spin = batch["cand_features"][bi, target, 1] > 0.5
        if gt_spin.any():
            spin_tot += int(gt_spin.sum().item())
            spin_ok += int((gt_spin & hit).sum().item())

        if r_win is not None and "aux_value_logit" in out:
            dec = r_win.abs() > 0.5
            if dec.any():
                val_tot += int(dec.sum().item())
                val_ok += int(((out["aux_value_logit"][dec] > 0) == (r_win[dec] > 0)).sum().item())

    return {
        "samples": tot,
        "nll": nll_sum / max(1, tot),
        "top1": r1 / max(1, tot),
        "top2": r2 / max(1, tot),
        "top3": r3 / max(1, tot),
        "top5": r5 / max(1, tot),
        "hold_acc": hold_ok / max(1, hold_tot),
        "spin_acc": spin_ok / max(1, spin_tot),
        "value_acc": val_ok / max(1, val_tot) if val_tot > 0 else 0.0,
    }


def compute_sample_weights(
    piece_idx: torch.Tensor,
    has_board_garbage: torch.Tensor,
    incoming_garbage: torch.Tensor,
    state_features: torch.Tensor,
    *,
    opener_alpha: float,
    opener_gamma: float,
    skirmish_weight: float,
) -> torch.Tensor:
    if opener_alpha <= 0.0 and abs(skirmish_weight - 1.0) < 1e-6:
        return torch.ones_like(piece_idx, dtype=torch.float32)
    t = piece_idx.float().clamp_min(0.0)
    w = 1.0 + float(opener_alpha) * torch.pow(torch.full_like(t, float(opener_gamma)), t)
    inc_pos = incoming_garbage[:, 0] > 0.0
    surge_ready = (state_features[:, 1] * 20.0) > 4.0
    skirmish_mask = has_board_garbage.bool() | inc_pos | surge_ready
    w = torch.where(skirmish_mask, w * float(skirmish_weight), w)
    return w / w.mean().clamp_min(1e-6)


def kl_weight_at_step(step: int, total_steps: int, kl_start: float, kl_end: float) -> float:
    if kl_start <= 0.0 and kl_end <= 0.0:
        return 0.0
    if total_steps <= 1:
        return float(kl_start)
    frac = min(1.0, max(0.0, step / float(total_steps - 1)))
    return float(kl_end + 0.5 * (kl_start - kl_end) * (1.0 + math.cos(math.pi * frac)))


def compute_multitask_losses(
    out: dict,
    batch: dict,
    target: torch.Tensor,
    weights: torch.Tensor,
    round_win: Optional[torch.Tensor],
    *,
    label_smoothing: float = 0.0,
    hold_aux_weight: float = 0.15,
    spin_aux_weight: float = 0.0,
    value_aux_weight: float = 0.05,
    teacher_logits: Optional[torch.Tensor] = None,
    kd_alpha: float = 0.0,
    kd_temp: float = 1.5,
):
    logits = out["logits"]
    mask = batch["cand_mask"]
    masked = logits.masked_fill(~mask, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    nll_hard = F.nll_loss(log_p, target, reduction="none")

    if label_smoothing > 0.0:
        valid_cnt = mask.float().sum(dim=-1).clamp_min(1.0)
        smooth_loss = -(log_p.masked_fill(~mask, 0.0).sum(dim=-1) / valid_cnt)
        per_ex_ce = (1.0 - label_smoothing) * nll_hard + label_smoothing * smooth_loss
    else:
        per_ex_ce = nll_hard
    ce_loss = (weights * per_ex_ce).mean()

    total = ce_loss
    kd_loss = torch.zeros((), device=logits.device)
    if teacher_logits is not None and kd_alpha > 0.0:
        t_masked = teacher_logits.masked_fill(~mask, -1e9)
        t_probs = F.softmax(t_masked / kd_temp, dim=-1)
        s_log_p = F.log_softmax(masked / kd_temp, dim=-1)
        # Safe masked cross-entropy (0 * -inf = 0)
        kd_per_ex = -(t_probs * s_log_p.masked_fill(~mask, 0.0)).sum(dim=-1) * (kd_temp * kd_temp)
        kd_loss = (weights * kd_per_ex).mean()
        total = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss

    # Auxiliary Hold-vs-No-Hold marginal probability loss
    hold_loss = torch.zeros((), device=logits.device)
    probs = F.softmax(masked, dim=-1) if (hold_aux_weight > 0.0 or spin_aux_weight > 0.0) else None
    bi = torch.arange(target.numel(), device=logits.device)
    if hold_aux_weight > 0.0:
        hu = batch["cand_hold_used"][..., 0] >= 0.5
        has_both = (mask & hu).any(dim=-1) & (mask & (~hu)).any(dim=-1)
        if has_both.any():
            p_hold = (probs * (mask & hu).float()).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            y_hold = hu[bi, target].float()
            hold_loss = F.binary_cross_entropy(p_hold[has_both], y_hold[has_both])
            total = total + hold_aux_weight * hold_loss

    # Auxiliary Spin/T-Spin marginal probability loss (sharpens B2B chain & Surge setups!)
    if spin_aux_weight > 0.0:
        sp = batch["cand_features"][..., 1] > 0.4
        has_sp = (mask & sp).any(dim=-1) & (mask & (~sp)).any(dim=-1)
        if has_sp.any():
            p_sp = (probs * (mask & sp).float()).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            y_sp = sp[bi, target].float()
            spin_loss = F.binary_cross_entropy(p_sp[has_sp], y_sp[has_sp])
            total = total + spin_aux_weight * spin_loss

    # Auxiliary Round-Win Value prediction loss
    val_loss = torch.zeros((), device=logits.device)
    if value_aux_weight > 0.0 and round_win is not None and "aux_value_logit" in out:
        dec = round_win.abs() > 0.5
        if dec.any():
            y_win = (round_win[dec] > 0.0).float()
            val_loss = F.binary_cross_entropy_with_logits(out["aux_value_logit"][dec], y_win)
            total = total + value_aux_weight * val_loss

    return total, ce_loss, kd_loss, hold_loss, val_loss


class ModelEMA:
    """Exponential Moving Average of model parameters (stored on GPU for zero-copy updates)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.997):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def cpu_state_dict(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def save_v5_checkpoint(path: Path, model: SpatialAfterstateV5, state_dict: dict, meta: dict):
    ckpt = {
        "feature_schema": FEATURE_SCHEMA_V4,
        "model_type": "v5_hybrid",
        "model_args": model.base_model_args,
        "model_state": state_dict,
        **meta,
    }
    torch.save(ckpt, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", default=None, help="Pretrained v3/v4/v5_hybrid checkpoint path")
    p.add_argument("--from-scratch", action="store_true", help="Initialize SpatialAfterstateV5 from scratch")
    p.add_argument("--channels", type=int, default=48)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--context-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--after-dim", type=int, default=96)
    p.add_argument("--set-d-model", type=int, default=160)
    p.add_argument("--set-layers", type=int, default=2)
    p.add_argument("--set-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--label-smoothing", type=float, default=0.0)

    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--opp-cache-dir", default="data/cache_v4_opp")
    p.add_argument("--include-train-opponents", action="store_true",
                   help="Train on both 5han + opponents of the 85 train matches (0 held-out leakage)")
    p.add_argument("--output-dir", required=True)

    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--warmup-new-epochs", type=int, default=0,
                   help="Initial epochs training ONLY new v4/v5 modules with frozen pretrained backbone")
    p.add_argument("--warmup-lr", type=float, default=8e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.2e-4, help="LR for pretrained backbone (or full model if scratch)")
    p.add_argument("--new-lr", type=float, default=4e-4, help="LR for new v4/v5 modules when fine-tuning")
    p.add_argument("--weight-decay", type=float, default=1.5e-2)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--opener-alpha", type=float, default=1.0)
    p.add_argument("--opener-gamma", type=float, default=0.95)
    p.add_argument("--skirmish-weight", type=float, default=1.4)
    p.add_argument("--hold-aux-weight", type=float, default=0.15)
    p.add_argument("--spin-aux-weight", type=float, default=0.0)
    p.add_argument("--value-aux-weight", type=float, default=0.05)

    p.add_argument("--kl-ref-ckpt", default=None, help="Optional reference policy for weak KL anchor")
    p.add_argument("--kl-start", type=float, default=0.0)
    p.add_argument("--kl-end", type=float, default=0.0)

    p.add_argument("--teacher-ckpts", nargs="*", default=None, help="Teacher ensemble checkpoints for KD")
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=1.5)

    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast on CUDA/ROCm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(Path(args.data_dir).glob("*.ttrm"))
    ds_5han = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=True)
    ref = read_split_reference(args.split_ref)
    indices, _ = split_v4_with_reference(ds_5han, ref)
    held_ids = set(ref["splits"]["validation"] + ref["splits"]["test"])

    train_5han = Subset(ds_5han, indices["train"])
    if args.include_train_opponents:
        train_paths = [fp for fp in paths if fp.stem.replace("league_", "") not in held_ids]
        ds_opp = CachedReplayDatasetV4(
            train_paths, cache_dir=args.opp_cache_dir, username="5han", include_meta=True, role="opponent"
        )
        assert set(ds_opp.groups).isdisjoint(held_ids), "LEAKAGE DETECTED in opponent pretrain dataset!"
        train_ds = ConcatDataset([train_5han, ds_opp])
        print(
            f"[BC v4] Universal X+ Train: 5han={len(train_5han)} + opp={len(ds_opp)} = {len(train_ds)} moves "
            f"(strictly 85 train matches, 0 held-out leakage)",
            flush=True,
        )
    else:
        train_ds = train_5han
        print(
            f"[BC v4] 5han Train={len(train_ds)} | Val={len(indices['validation'])} | Test={len(indices['test'])}",
            flush=True,
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_v4_batch, num_workers=0)
    val_loader = DataLoader(Subset(ds_5han, indices["validation"]), batch_size=96, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)
    test_loader = DataLoader(Subset(ds_5han, indices["test"]), batch_size=96, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)

    if args.from_scratch or not args.init_from:
        model = SpatialAfterstateV5(
            channels=args.channels,
            blocks=args.blocks,
            context_dim=args.context_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            label_smoothing=0.0,
            after_dim=args.after_dim,
            set_d_model=args.set_d_model,
            set_layers=args.set_layers,
            set_heads=args.set_heads,
        ).to(device)
        is_pretrained_v5 = False
    else:
        ck_probe = torch.load(args.init_from, map_location="cpu", weights_only=True)
        is_pretrained_v5 = ck_probe.get("model_type") == "v5_hybrid"
        model = SpatialAfterstateV5.from_pretrained_checkpoint(
            args.init_from,
            dropout=args.dropout,
            after_dim=None if is_pretrained_v5 else args.after_dim,
            set_d_model=None if is_pretrained_v5 else args.set_d_model,
            set_layers=None if is_pretrained_v5 else args.set_layers,
            set_heads=None if is_pretrained_v5 else args.set_heads,
            device=device,
        )

    n_tot = sum(x.numel() for x in model.parameters())
    print(
        f"[BC v4] {out_dir.name} | params={n_tot/1e6:.2f}M | init={args.init_from or 'scratch'} "
        f"| ch={model.base_model_args['channels']}x{model.base_model_args['blocks']} "
        f"| lr={args.lr}/{args.new_lr} hold_aux={args.hold_aux_weight} val_aux={args.value_aux_weight} "
        f"ema={args.ema_decay} teachers={len(args.teacher_ckpts or [])}",
        flush=True,
    )

    ref_kl_model = None
    if args.kl_ref_ckpt and (args.kl_start > 0.0 or args.kl_end > 0.0):
        ref_kl_model = load_model(args.kl_ref_ckpt, device=device)
        ref_kl_model.eval()
        for x in ref_kl_model.parameters():
            x.requires_grad_(False)

    teachers: List[torch.nn.Module] = []
    if args.teacher_ckpts:
        for tcp in args.teacher_ckpts:
            tm = load_model(tcp, device=device)
            tm.eval()
            for x in tm.parameters():
                x.requires_grad_(False)
            teachers.append(tm)
        print(f"[BC v4] Loaded {len(teachers)} teacher models for Knowledge Distillation (alpha={args.kd_alpha}, T={args.kd_temp})", flush=True)

    init_val = evaluate_bc_detailed(model, val_loader, device)
    print(
        f"[Epoch 00] val top1={init_val['top1']*100:.2f}% top3={init_val['top3']*100:.2f}% "
        f"nll={init_val['nll']:.4f} hold={init_val['hold_acc']*100:.2f}% spin={init_val['spin_acc']*100:.2f}%",
        flush=True,
    )

    # Optional Phase A: Freeze pretrained backbone, warm up new v4/v5 afterstate + set-transformer modules
    if args.warmup_new_epochs > 0 and args.init_from and not is_pretrained_v5:
        for x in model.base_backbone_parameters():
            x.requires_grad_(False)
        w_params = list(model.v4_adapter_parameters())
        w_opt = torch.optim.AdamW(w_params, lr=args.warmup_lr, weight_decay=1e-2)
        w_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            w_opt, T_max=max(1, args.warmup_new_epochs * len(train_loader)), eta_min=args.new_lr
        )
        for we in range(1, args.warmup_new_epochs + 1):
            t0 = time.perf_counter()
            model.eval()
            for mod in (model.garbage_stem, model.context_adapter, model.cand_adapter,
                        model.after_cnn, model.after_transformer, model.aux_value_head):
                mod.train()
            ce_s = nb = 0
            for batch in train_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                target = batch.pop("target_idx")
                pidx = batch.pop("piece_idx")
                has_gb = batch.pop("has_board_garbage")
                r_win = batch.pop("round_win", None)
                batch.pop("round_steps_left", None)
                w = compute_sample_weights(
                    pidx, has_gb, batch["incoming_garbage"], batch["state_features"],
                    opener_alpha=args.opener_alpha, opener_gamma=args.opener_gamma, skirmish_weight=args.skirmish_weight,
                )
                t_logits = None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if teachers:
                        with torch.no_grad():
                            t_logits = sum(tm(**batch)["logits"] for tm in teachers) / float(len(teachers))
                    out = model(**batch)
                out_f = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
                loss, ce_l, _, _, _ = compute_multitask_losses(
                    out_f, batch, target, w, r_win,
                    label_smoothing=args.label_smoothing,
                    hold_aux_weight=args.hold_aux_weight,
                    spin_aux_weight=args.spin_aux_weight,
                    value_aux_weight=args.value_aux_weight,
                    teacher_logits=t_logits.float() if t_logits is not None else None,
                    kd_alpha=args.kd_alpha if teachers else 0.0,
                    kd_temp=args.kd_temp,
                )
                w_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(w_params, 1.0)
                w_opt.step()
                w_sched.step()
                ce_s += float(ce_l.item())
                nb += 1
            vm = evaluate_bc_detailed(model, val_loader, device)
            print(
                f"[Warmup {we:02d}/{args.warmup_new_epochs:02d}] ({time.perf_counter()-t0:5.1f}s) ce={ce_s/max(1,nb):.4f} | "
                f"val top1={vm['top1']*100:.2f}% top3={vm['top3']*100:.2f}% nll={vm['nll']:.4f} "
                f"hold={vm['hold_acc']*100:.2f}% spin={vm['spin_acc']*100:.2f}%",
                flush=True,
            )
        for x in model.base_backbone_parameters():
            x.requires_grad_(True)

    if args.from_scratch or not args.init_from or is_pretrained_v5:
        param_groups = [{"params": list(model.parameters()), "lr": args.lr}]
    else:
        param_groups = [
            {"params": list(model.base_backbone_parameters()), "lr": args.lr},
            {"params": list(model.v4_adapter_parameters()), "lr": args.new_lr},
        ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    # Linear 3% warmup -> cosine decay
    warmup_steps = max(1, int(0.03 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    best_nll = float("inf")
    best_top1 = -1.0
    best_epoch = 0
    best_val = None
    best_state = None
    best_used_ema = False
    no_improve = 0
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        ce_s = kd_s = h_s = v_s = kl_s = 0.0
        nb = 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("target_idx")
            pidx = batch.pop("piece_idx")
            has_gb = batch.pop("has_board_garbage")
            r_win = batch.pop("round_win", None)
            batch.pop("round_steps_left", None)

            w = compute_sample_weights(
                pidx, has_gb, batch["incoming_garbage"], batch["state_features"],
                opener_alpha=args.opener_alpha, opener_gamma=args.opener_gamma, skirmish_weight=args.skirmish_weight,
            )
            t_logits = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if teachers:
                    with torch.no_grad():
                        t_logits = sum(tm(**batch)["logits"] for tm in teachers) / float(len(teachers))
                out = model(**batch)
            out_f = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            loss, ce_l, kd_l, hold_l, val_l = compute_multitask_losses(
                out_f, batch, target, w, r_win,
                label_smoothing=args.label_smoothing,
                hold_aux_weight=args.hold_aux_weight,
                spin_aux_weight=args.spin_aux_weight,
                value_aux_weight=args.value_aux_weight,
                teacher_logits=t_logits.float() if t_logits is not None else None,
                kd_alpha=args.kd_alpha if teachers else 0.0,
                kd_temp=args.kd_temp,
            )

            kl_w = kl_weight_at_step(global_step, total_steps, args.kl_start, args.kl_end)
            if ref_kl_model is not None and kl_w > 0.0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ref_logits = ref_kl_model(**batch)["logits"].float()
                kl_l = exact_categorical_kl(out_f["logits"], ref_logits, batch["cand_mask"]).mean()
                loss = loss + kl_w * kl_l
            else:
                kl_l = torch.zeros((), device=device)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            global_step += 1

            ce_s += float(ce_l.item())
            kd_s += float(kd_l.item())
            h_s += float(hold_l.item())
            v_s += float(val_l.item())
            kl_s += float(kl_l.item())
            nb += 1

        raw_val = evaluate_bc_detailed(model, val_loader, device)
        chosen_val = raw_val
        chosen_is_ema = False
        ema_val = None
        if ema is not None:
            raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow)
            ema_val = evaluate_bc_detailed(model, val_loader, device)
            model.load_state_dict(raw_backup)
            if (ema_val["nll"] < raw_val["nll"] - 1e-4) or (
                ema_val["top1"] > raw_val["top1"] + 3e-4 and ema_val["nll"] <= raw_val["nll"] + 0.004
            ):
                chosen_val = ema_val
                chosen_is_ema = True

        dt = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "sec": round(dt, 1),
            "train_ce": ce_s / max(1, nb),
            "train_kd": kd_s / max(1, nb),
            "train_hold": h_s / max(1, nb),
            "train_val": v_s / max(1, nb),
            "raw_val": raw_val,
            "ema_val": ema_val,
            "used_ema": chosen_is_ema,
        }
        history.append(rec)
        ema_tag = "EMA" if chosen_is_ema else "RAW"
        print(
            f"[Epoch {epoch:02d}] ({dt:5.1f}s) ce={rec['train_ce']:.4f} holdL={rec['train_hold']:.3f} | "
            f"[{ema_tag}] val top1={chosen_val['top1']*100:.2f}% top3={chosen_val['top3']*100:.2f}% "
            f"nll={chosen_val['nll']:.4f} hold={chosen_val['hold_acc']*100:.2f}% spin={chosen_val['spin_acc']*100:.2f}%",
            flush=True,
        )

        improved = (chosen_val["nll"] < best_nll - 1e-4) or (
            chosen_val["top1"] > best_top1 + 3e-4 and chosen_val["nll"] <= best_nll + 0.005
        )
        if chosen_val["nll"] < best_nll:
            best_nll = chosen_val["nll"]
        if chosen_val["top1"] > best_top1:
            best_top1 = chosen_val["top1"]
        if improved:
            best_epoch = epoch
            best_val = dict(chosen_val)
            best_used_ema = chosen_is_ema
            best_state = ema.cpu_state_dict() if chosen_is_ema else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            save_v5_checkpoint(
                out_dir / "best.pt",
                model,
                best_state,
                {
                    "epoch": best_epoch,
                    "best_top1": best_val["top1"],
                    "best_nll": best_val["nll"],
                    "used_ema": best_used_ema,
                    "config": {
                        "player": "5han",
                        "model_type": "v5_hybrid",
                        "feature_schema": FEATURE_SCHEMA_V4,
                        "name": out_dir.name,
                        "model_args": model.base_model_args,
                        **vars(args),
                    },
                },
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[BC v4] Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    # Final Held-Out Test + 4-Phase Diagnostic
    model.load_state_dict(best_state)
    model.eval()
    test_m = evaluate_bc_detailed(model, test_loader, device)

    ds_eval = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=False)
    eval_test_loader = DataLoader(Subset(ds_eval, indices["test"]), batch_size=96, shuffle=False, collate_fn=collate_v4_batch, num_workers=0)
    meta = build_or_load_test_phase_meta(args.data_dir, args.split_ref)
    masks = build_phase_masks(meta)
    four_phase = evaluate_model_4phase(model, eval_test_loader, masks, device, ref_model=None, expected_targets=None)

    save_v5_checkpoint(
        out_dir / "best.pt",
        model,
        best_state,
        {
            "epoch": best_epoch,
            "best_top1": best_val["top1"],
            "best_nll": best_val["nll"],
            "used_ema": best_used_ema,
            "config": {
                "player": "5han",
                "model_type": "v5_hybrid",
                "feature_schema": FEATURE_SCHEMA_V4,
                "name": out_dir.name,
                "model_args": model.base_model_args,
                **vars(args),
            },
            "test_metrics": test_m,
            "four_phase_test": four_phase,
        },
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "player": "5han",
                "model_type": "v5_hybrid",
                "feature_schema": FEATURE_SCHEMA_V4,
                "name": out_dir.name,
                "model_args": model.base_model_args,
                **vars(args),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "used_ema": best_used_ema,
                "validation": best_val,
                "test": test_m,
                "four_phase_test": four_phase,
                "epochs": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[BC v4] DONE {out_dir.name} best_ep={best_epoch} ({'EMA' if best_used_ema else 'RAW'}) | "
        f"Val top1={best_val['top1']*100:.2f}% nll={best_val['nll']:.4f} | "
        f"Test top1={test_m['top1']*100:.2f}% top2={test_m['top2']*100:.2f}% top3={test_m['top3']*100:.2f}% "
        f"nll={test_m['nll']:.4f} hold={test_m['hold_acc']*100:.2f}% spin={test_m['spin_acc']*100:.2f}%",
        flush=True,
    )
    print(
        f"  4-Phase Test: Opener={four_phase['opener']['top1']*100:.2f}% ({four_phase['opener']['nll']:.4f}) | "
        f"CleanMid={four_phase['clean_mid']['top1']*100:.2f}% ({four_phase['clean_mid']['nll']:.4f}) | "
        f"GbSkrm={four_phase['garbage_skirmish']['top1']*100:.2f}% ({four_phase['garbage_skirmish']['nll']:.4f}) | "
        f"Crisis={four_phase['crisis']['top1']*100:.2f}% ({four_phase['crisis']['nll']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
