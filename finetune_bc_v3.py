"""Stage 2 BC v3: Fine-tune v29 SpatialPolicy -> SpatialPolicyV4 (Zero-Init Residual Adapters).

Features:
  - 100% v29 weight preservation at Epoch 0 via Zero-Init Residual Adapters
    (garbage_stem + context_adapter + cand_adapter + optional 1-layer Set-Attention).
  - Exact locked match-level Train/Val/Test split (85 / 4 / 4 matches, 0 mirror aug).
  - Opener exponential decay weighting: w_open(t) = 1 + alpha * (gamma ** t).
  - Garbage skirmish & Surge turn upweighting (1.5x - 2.0x).
  - Cosine KL-to-v29 annealing (e.g., 0.05 -> 0.005) or constant weak KL.
  - Built-in 4-phase Held-Out Test diagnostic at completion.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from inference import load_model
from models.spatial_policy_v4 import SpatialPolicyV4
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
def evaluate_loader(model, loader, device):
    model.eval()
    total = top1 = top3 = 0
    nll_sum = 0.0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        for mk in ("piece_idx", "has_board_garbage", "round_win", "round_steps_left"):
            batch.pop(mk, None)
        out = model(**batch)
        logits = out["logits"]
        mask = batch["cand_mask"]
        log_p = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
        nll_sum += F.nll_loss(log_p, target, reduction="sum").item()
        top1 += (logits.argmax(dim=-1) == target).sum().item()
        k3 = min(3, logits.shape[-1])
        top3 += (logits.topk(k3, dim=-1).indices == target[:, None]).any(dim=-1).sum().item()
        total += target.numel()
    return {
        "samples": total,
        "nll": nll_sum / max(1, total),
        "top1": top1 / max(1, total),
        "top3": top3 / max(1, total),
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
    """Opener exponential decay * garbage-skirmish/surge upweighting, normalized to mean 1."""
    t = piece_idx.float().clamp_min(0.0)
    w = 1.0 + float(opener_alpha) * torch.pow(torch.full_like(t, float(opener_gamma)), t)
    inc_pos = incoming_garbage[:, 0] > 0.0
    surge_ready = (state_features[:, 1] * 20.0) > 4.0  # b2b >= 5 (charged surge)
    skirmish_mask = has_board_garbage.bool() | inc_pos | surge_ready
    w = torch.where(skirmish_mask, w * float(skirmish_weight), w)
    return w / w.mean().clamp_min(1e-6)


def kl_weight_at_step(step: int, total_steps: int, kl_start: float, kl_end: float, schedule: str) -> float:
    if schedule == "constant" or total_steps <= 1:
        return float(kl_start)
    frac = min(1.0, max(0.0, step / float(total_steps - 1)))
    return float(kl_end + 0.5 * (kl_start - kl_end) * (1.0 + math.cos(math.pi * frac)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--output-dir", default="runs/stage2_bc_v3/v4_base")
    p.add_argument("--use-set-attn", action="store_true")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--warmup-adapter-epochs", type=int, default=0,
                   help="Initial epochs training ONLY zero-init v4 adapters with frozen v29 backbone")
    p.add_argument("--warmup-lr", type=float, default=1e-3, help="LR during adapter-only warmup")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4, help="LR for pretrained v29 backbone")
    p.add_argument("--adapter-lr", type=float, default=3e-4, help="LR for zero-init v4 adapters")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--opener-alpha", type=float, default=1.2)
    p.add_argument("--opener-gamma", type=float, default=0.95)
    p.add_argument("--skirmish-weight", type=float, default=1.5)
    p.add_argument("--kl-base-start", type=float, default=0.05)
    p.add_argument("--kl-base-end", type=float, default=0.005)
    p.add_argument("--kl-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Stage 2 BC v3] dir={out_dir} set_attn={args.use_set_attn} lr={args.lr}/{args.adapter_lr} "
        f"open=({args.opener_alpha},{args.opener_gamma}) skrm={args.skirmish_weight} "
        f"kl={args.kl_base_start}->{args.kl_base_end} ({args.kl_schedule}) device={device}",
        flush=True,
    )

    paths = sorted(Path(args.data_dir).glob("*.ttrm"))
    ds = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=True)
    ds.sources = [{"file": str(fp), "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()} for fp in paths]
    ref = read_split_reference(args.split_ref)
    indices, split_groups = split_v4_with_reference(ds, ref)
    print(
        f"[Stage 2 BC v3] Splits: train={len(indices['train'])}, val={len(indices['validation'])}, test={len(indices['test'])}",
        flush=True,
    )

    train_loader = DataLoader(
        Subset(ds, indices["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_v4_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(ds, indices["validation"]),
        batch_size=128,
        shuffle=False,
        collate_fn=collate_v4_batch,
        num_workers=0,
    )
    test_loader = DataLoader(
        Subset(ds, indices["test"]),
        batch_size=128,
        shuffle=False,
        collate_fn=collate_v4_batch,
        num_workers=0,
    )

    model = SpatialPolicyV4.from_v3_checkpoint(
        args.base_ckpt, use_set_attn=args.use_set_attn, dropout=args.dropout, device=device
    )
    ref_v29 = load_model(args.base_ckpt, device=device)
    ref_v29.eval()
    for p_ in ref_v29.parameters():
        p_.requires_grad_(False)

    # Verify exact Epoch-0 parity on validation set
    init_val = evaluate_loader(model, val_loader, device)
    print(
        f"[Epoch 00] init val top1={init_val['top1']:.4f} top3={init_val['top3']:.4f} nll={init_val['nll']:.4f}",
        flush=True,
    )

    # Optional Phase A: Adapter-only warmup with frozen v29 backbone (forces garbage/v4 features to activate!)
    if args.warmup_adapter_epochs > 0:
        for p_ in model.base_backbone_parameters():
            p_.requires_grad_(False)
        w_opt = torch.optim.AdamW(list(model.v4_adapter_parameters()), lr=args.warmup_lr, weight_decay=1e-3)
        w_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            w_opt, T_max=max(1, args.warmup_adapter_epochs * len(train_loader)), eta_min=args.adapter_lr
        )
        for we in range(1, args.warmup_adapter_epochs + 1):
            t0 = time.perf_counter()
            model.eval()  # keep frozen backbone deterministic
            for m_ in (model.garbage_stem, model.context_adapter, model.cand_adapter):
                m_.train()
            if model.set_attn is not None:
                model.set_attn.train()
            ce_s = nb = 0
            for batch in train_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                target = batch.pop("target_idx")
                pidx = batch.pop("piece_idx")
                has_gb = batch.pop("has_board_garbage")
                batch.pop("round_win", None)
                batch.pop("round_steps_left", None)
                weights = compute_sample_weights(
                    pidx, has_gb, batch["incoming_garbage"], batch["state_features"],
                    opener_alpha=args.opener_alpha, opener_gamma=args.opener_gamma, skirmish_weight=args.skirmish_weight,
                )
                logits = model(**batch)["logits"]
                mask = batch["cand_mask"]
                log_p = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
                loss = (weights * F.nll_loss(log_p, target, reduction="none")).mean()
                w_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.v4_adapter_parameters()), 1.0)
                w_opt.step()
                w_sched.step()
                ce_s += float(loss.item())
                nb += 1
            vm = evaluate_loader(model, val_loader, device)
            print(
                f"[Warmup {we:02d}/{args.warmup_adapter_epochs:02d}] ({time.perf_counter()-t0:4.1f}s) "
                f"ce={ce_s/max(1,nb):.4f} | val top1={vm['top1']*100:.2f}% top3={vm['top3']*100:.2f}% nll={vm['nll']:.4f}",
                flush=True,
            )
        for p_ in model.base_backbone_parameters():
            p_.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.base_backbone_parameters()), "lr": args.lr},
            {"params": list(model.v4_adapter_parameters()), "lr": args.adapter_lr},
        ],
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    best_nll = float("inf")
    best_top1 = -1.0
    best_epoch = 0
    best_state = None
    best_val = None
    epochs_no_improve = 0
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        ce_sum = kl_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("target_idx")
            pidx = batch.pop("piece_idx")
            has_gb = batch.pop("has_board_garbage")
            batch.pop("round_win", None)
            batch.pop("round_steps_left", None)

            weights = compute_sample_weights(
                pidx, has_gb, batch["incoming_garbage"], batch["state_features"],
                opener_alpha=args.opener_alpha,
                opener_gamma=args.opener_gamma,
                skirmish_weight=args.skirmish_weight,
            )

            out = model(**batch)
            logits = out["logits"]
            mask = batch["cand_mask"]
            log_p = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
            per_ex_ce = F.nll_loss(log_p, target, reduction="none")
            ce_loss = (weights * per_ex_ce).mean()

            kl_w = kl_weight_at_step(global_step, total_steps, args.kl_base_start, args.kl_base_end, args.kl_schedule)
            if kl_w > 0.0:
                with torch.no_grad():
                    ref_logits = ref_v29(**batch)["logits"]
                kl_loss = exact_categorical_kl(logits, ref_logits, mask).mean()
                loss = ce_loss + kl_w * kl_loss
            else:
                kl_loss = torch.zeros((), device=device)
                loss = ce_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            ce_sum += float(ce_loss.item())
            kl_sum += float(kl_loss.item())
            n_batches += 1

        val_m = evaluate_loader(model, val_loader, device)
        dt = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "sec": round(dt, 1),
            "train_ce": ce_sum / max(1, n_batches),
            "train_kl": kl_sum / max(1, n_batches),
            "kl_weight_end": kl_weight_at_step(global_step, total_steps, args.kl_base_start, args.kl_base_end, args.kl_schedule),
            "validation": val_m,
        }
        history.append(rec)
        print(
            f"[Epoch {epoch:02d}] ({dt:4.1f}s) ce={rec['train_ce']:.4f} kl={rec['train_kl']:.4f} (w={rec['kl_weight_end']:.4f}) | "
            f"val top1={val_m['top1']*100:.2f}% top3={val_m['top3']*100:.2f}% nll={val_m['nll']:.4f}",
            flush=True,
        )

        # Select best checkpoint primarily by Val NLL (better calibration + Top-1 tiebreak)
        improved = (val_m["nll"] < best_nll - 1e-4) or (val_m["top1"] > best_top1 + 2e-4 and val_m["nll"] <= best_nll + 0.005)
        if val_m["nll"] < best_nll:
            best_nll = val_m["nll"]
        if val_m["top1"] > best_top1:
            best_top1 = val_m["top1"]
        if improved:
            best_epoch = epoch
            best_val = dict(val_m)
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            epochs_no_improve = 0
            # Persist best checkpoint incrementally after every improved epoch
            torch.save(
                {
                    "feature_schema": FEATURE_SCHEMA_V4,
                    "model_type": "v4",
                    "model_args": model.base_model_args,
                    "model_state": best_state,
                    "epoch": best_epoch,
                    "best_top1": best_val["top1"],
                    "best_nll": best_val["nll"],
                    "config": {
                        "player": "5han",
                        "model_type": "v4",
                        "feature_schema": FEATURE_SCHEMA_V4,
                        "name": out_dir.name,
                        "model_args": model.base_model_args,
                        **vars(args),
                    },
                },
                out_dir / "best.pt",
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[Stage 2 BC v3] Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    # Save best.pt & evaluate Held-Out Test + 4-phase diagnostic
    model.load_state_dict(best_state)
    model.eval()
    test_m = evaluate_loader(model, test_loader, device)

    # Clean test loader without meta keys for diagnose_4phase compatibility
    ds_eval = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=False)
    ds_eval.sources = ds.sources
    eval_test_loader = DataLoader(
        Subset(ds_eval, indices["test"]), batch_size=128, shuffle=False, collate_fn=collate_v4_batch, num_workers=0
    )
    meta = build_or_load_test_phase_meta(args.data_dir, args.split_ref)
    masks = build_phase_masks(meta)
    four_phase = evaluate_model_4phase(
        model, eval_test_loader, masks, device, ref_model=ref_v29, expected_targets=None
    )

    ckpt = {
        "feature_schema": FEATURE_SCHEMA_V4,
        "model_type": "v4",
        "model_args": model.base_model_args,
        "model_state": best_state,
        "epoch": best_epoch,
        "best_top1": best_val["top1"],
        "best_nll": best_val["nll"],
        "config": {
            "player": "5han",
            "model_type": "v4",
            "feature_schema": FEATURE_SCHEMA_V4,
            "name": out_dir.name,
            "model_args": model.base_model_args,
            **vars(args),
        },
        "test_metrics": test_m,
        "four_phase_test": four_phase,
    }
    torch.save(ckpt, out_dir / "best.pt")
    (out_dir / "config.json").write_text(json.dumps(ckpt["config"], indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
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
        f"[Stage 2 BC v3] DONE best_ep={best_epoch} | Val top1={best_val['top1']*100:.2f}% nll={best_val['nll']:.4f} | "
        f"Test top1={test_m['top1']*100:.2f}% top3={test_m['top3']*100:.2f}% nll={test_m['nll']:.4f}",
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
