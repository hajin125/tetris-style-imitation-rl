"""Stage 2: Fine-tune the Stage 1 archive-pretrained SpatialPolicy (v29) on target player (5han).

Uses the locked match-level Train/Val/Test split with zero mirror augmentation and
weak KL regularization toward Stage 1 pi_base to prevent small-data catastrophic forgetting.
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import CachedReplayDataset, FEATURE_SCHEMA, collate_tetris_batch
from inference import load_model
from split_protocol import read_split_reference, split_with_reference


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def exact_kl(logits_p: torch.Tensor, logits_q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Analytical per-state Categorical KL(P || Q) over variable-K legal candidates."""
    log_p = F.log_softmax(logits_p.masked_fill(~mask, -1e9), dim=-1)
    log_q = F.log_softmax(logits_q.masked_fill(~mask, -1e9), dim=-1)
    p = log_p.exp().masked_fill(~mask, 0.0)
    kl = (p * (log_p - log_q)).masked_fill(~mask, 0.0).sum(dim=-1)
    return kl.mean()


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    total = 0
    top1 = 0
    top3 = 0
    nll_sum = 0.0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        out = model(**batch)
        logits = out["logits"]
        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_probs, target, reduction="sum").item()
        nll_sum += nll
        preds = logits.argmax(dim=-1)
        top1 += (preds == target).sum().item()
        k3 = min(3, logits.shape[-1])
        top3_idx = logits.topk(k3, dim=-1).indices
        top3 += (top3_idx == target[:, None]).any(dim=-1).sum().item()
        total += target.numel()
    return {
        "samples": total,
        "nll": nll_sum / max(1, total),
        "top1": top1 / max(1, total),
        "top3": top3 / max(1, total),
    }


def load_5han_splits(data_dir: str, split_ref_path: str, cache_dir: str = "data/cache", player: str = "5han"):
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    if not paths:
        raise FileNotFoundError(f"No .ttrm files in {data_dir}")
    ds = CachedReplayDataset(paths, cache_dir=cache_dir, username=player)
    ds.sources = [{"file": str(p), "sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest()} for p in paths]
    ref = read_split_reference(split_ref_path)
    indices, split_groups = split_with_reference(ds, ref, player)
    return ds, indices, split_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ckpt", default="runs/5han/v29/archive_pretrain_seed42/best.pt")
    parser.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    parser.add_argument("--data-dir", default="data/5han_augmented")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output-dir", default="runs/stage2_bc")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--kl-base", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 2 BC] Device={device}, Base={args.base_ckpt}, kl_base={args.kl_base}, lr={args.lr}", flush=True)
    ds, indices, split_groups = load_5han_splits(args.data_dir, args.split_ref, args.cache_dir)
    print(f"[Stage 2 BC] Splits: train={len(indices['train'])}, val={len(indices['validation'])}, test={len(indices['test'])}", flush=True)

    train_loader = DataLoader(
        Subset(ds, indices["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_tetris_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(ds, indices["validation"]),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_tetris_batch,
        num_workers=0,
    )
    test_loader = DataLoader(
        Subset(ds, indices["test"]),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_tetris_batch,
        num_workers=0,
    )

    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    model = load_model(args.base_ckpt, device=device)
    base_model = load_model(args.base_ckpt, device=device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    init_val = evaluate_loader(model, val_loader, device)
    print(f"[Epoch 00] init val top1={init_val['top1']:.4f} top3={init_val['top3']:.4f} nll={init_val['nll']:.4f}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val_top1 = init_val["top1"]
    best_val_nll = init_val["nll"]
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        ce_sum = 0.0
        kl_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            ce_loss = out["loss"]
            if args.kl_base > 0:
                with torch.no_grad():
                    base_batch = {k: v for k, v in batch.items() if k != "target_idx"}
                    base_logits = base_model(**base_batch)["logits"]
                kl_loss = exact_kl(out["logits"], base_logits, batch["cand_mask"])
                loss = ce_loss + args.kl_base * kl_loss
            else:
                kl_loss = torch.zeros((), device=device)
                loss = ce_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ce_sum += float(ce_loss.item())
            kl_sum += float(kl_loss.item())
            n_batches += 1

        scheduler.step()
        val_metrics = evaluate_loader(model, val_loader, device)
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_ce": ce_sum / max(1, n_batches),
            "train_kl_base": kl_sum / max(1, n_batches),
            "validation": val_metrics,
            "seconds": round(dt, 2),
        }
        history.append(row)
        print(
            f"[Epoch {epoch:02d}] ({dt:.1f}s) train_ce={row['train_ce']:.4f} kl={row['train_kl_base']:.4f} "
            f"| val top1={val_metrics['top1']:.4f} top3={val_metrics['top3']:.4f} nll={val_metrics['nll']:.4f}",
            flush=True,
        )

        # Select best by validation NLL / Top-1 (prefer strictly better top1 or tie with lower NLL)
        improved = (val_metrics["top1"] > best_val_top1 + 1e-6) or (
            abs(val_metrics["top1"] - best_val_top1) <= 1e-6 and val_metrics["nll"] < best_val_nll
        )
        if improved:
            best_val_top1 = val_metrics["top1"]
            best_val_nll = val_metrics["nll"]
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[Stage 2 BC] Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_final = evaluate_loader(model, val_loader, device)
    test_final = evaluate_loader(model, test_loader, device)
    base_test = evaluate_loader(base_model, test_loader, device)
    print(f"[Stage 2 BC] Best epoch={best_epoch} | Val top1={val_final['top1']:.4f} nll={val_final['nll']:.4f}", flush=True)
    print(f"[Stage 2 BC] Held-out Test: Stage1 base top1={base_test['top1']:.4f} nll={base_test['nll']:.4f} -> Stage2 BC top1={test_final['top1']:.4f} top3={test_final['top3']:.4f} nll={test_final['nll']:.4f}", flush=True)

    ckpt_out = {
        "feature_schema": FEATURE_SCHEMA,
        "model_type": base_ckpt["model_type"],
        "model_args": base_ckpt["model_args"],
        "model_state": best_state,
        "epoch": best_epoch,
        "best_top1": best_val_top1,
        "config": {
            "player": "5han",
            "name": "stage2_bc_from_v29",
            "model_type": base_ckpt["model_type"],
            "model_args": base_ckpt["model_args"],
            "feature_variant": None,
            "base_ckpt": args.base_ckpt,
            "kl_base": args.kl_base,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "splits": split_groups,
        },
    }
    torch.save(ckpt_out, out_dir / "best.pt")
    (out_dir / "config.json").write_text(json.dumps(ckpt_out["config"], indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "initial_validation": init_val,
                "best_epoch": best_epoch,
                "best_validation": val_final,
                "stage1_base_test": base_test,
                "stage2_bc_test": test_final,
                "epochs": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Stage 2 BC] Saved {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
