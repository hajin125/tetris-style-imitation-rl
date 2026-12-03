"""Step 4.1: Offline Critic Pretraining from real 5han .ttrm round win/loss outcomes.

Freezes the Stage 2 BC v3 policy backbone completely and trains ONLY `SpatialActorCriticV4.value_head`
to predict discounted Monte Carlo round return:
    G_t = (gamma ** steps_left) * round_win   (round_win in {-1, +1})

Eliminates cold-start critic noise in Stage 3 RL so GAE advantages are accurate from Update 1.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from rl_algo.actor_critic import SpatialActorCriticV4
from split_protocol import read_split_reference
from v4_features import CachedReplayDatasetV4, collate_v4_batch, split_v4_with_reference


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def eval_critic(model: SpatialActorCriticV4, loader: DataLoader, gamma: float, device: torch.device) -> dict:
    model.eval()
    preds, targets, wins = [], [], []
    for batch in loader:
        r_win = batch.pop("round_win").to(device, non_blocking=True).float()
        s_left = batch.pop("round_steps_left").to(device, non_blocking=True).float()
        batch.pop("piece_idx", None)
        batch.pop("has_board_garbage", None)
        batch.pop("target_idx", None)
        valid = r_win.abs() > 0.5
        if not valid.any():
            continue
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        val = model(**batch)["value"][valid]
        ret = (gamma ** s_left[valid]) * r_win[valid]
        preds.append(val.cpu().numpy())
        targets.append(ret.cpu().numpy())
        wins.append((r_win[valid] > 0).float().cpu().numpy())

    p_arr = np.concatenate(preds)
    y_arr = np.concatenate(targets)
    w_arr = np.concatenate(wins)
    mse = float(np.mean((p_arr - y_arr) ** 2))
    var_y = float(np.var(y_arr))
    ev = 1.0 - float(np.var(y_arr - p_arr)) / max(1e-8, var_y)
    acc = float(np.mean((p_arr > 0.0) == (w_arr > 0.5)))
    auc = float(roc_auc_score(w_arr, p_arr)) if len(np.unique(w_arr)) == 2 else 0.5
    return {"samples": len(p_arr), "mse": mse, "explained_var": ev, "win_acc": acc, "win_auc": auc}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bc-ckpt", required=True, help="Stage 2 BC v3 checkpoint (feature_schema=4)")
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache_v4")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--output", default="runs/stage2_bc_v3/critic_pretrained.pt")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    paths = sorted(Path(args.data_dir).glob("*.ttrm"))
    ds = CachedReplayDatasetV4(paths, cache_dir=args.cache_dir, username="5han", include_meta=True)
    ref = read_split_reference(args.split_ref)
    indices, _ = split_v4_with_reference(ds, ref)

    train_loader = DataLoader(Subset(ds, indices["train"]), batch_size=args.batch_size, shuffle=True, collate_fn=collate_v4_batch)
    val_loader = DataLoader(Subset(ds, indices["validation"]), batch_size=256, shuffle=False, collate_fn=collate_v4_batch)
    test_loader = DataLoader(Subset(ds, indices["test"]), batch_size=256, shuffle=False, collate_fn=collate_v4_batch)

    model = SpatialActorCriticV4.from_bc_checkpoint(args.bc_ckpt, device=device)
    # Freeze policy backbone 100%; train ONLY value_head
    for p_ in model.policy_parameters():
        p_.requires_grad_(False)
    model.detach_value_backbone = True

    opt = torch.optim.AdamW(model.value_parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader), eta_min=1e-5)

    init_val = eval_critic(model, val_loader, args.gamma, device)
    print(f"[Critic Pretrain] Init Val: mse={init_val['mse']:.4f} EV={init_val['explained_var']:.4f} AUC={init_val['win_auc']:.4f} Acc={init_val['win_acc']*100:.1f}%", flush=True)

    best_mse = float("inf")
    best_state = None
    best_val = None
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.eval()  # keep backbone deterministic
        model.value_head.train()
        loss_sum = n_b = 0
        for batch in train_loader:
            r_win = batch.pop("round_win").to(device, non_blocking=True).float()
            s_left = batch.pop("round_steps_left").to(device, non_blocking=True).float()
            batch.pop("piece_idx", None)
            batch.pop("has_board_garbage", None)
            batch.pop("target_idx", None)
            valid = r_win.abs() > 0.5
            if not valid.any():
                continue
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.no_grad():
                # Fast forward through frozen policy; detach_value_backbone=True isolates value_head grad
                pass
            val = model(**batch)["value"][valid]
            ret = (args.gamma ** s_left[valid]) * r_win[valid]
            loss = 0.5 * F.mse_loss(val, ret)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value_parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1

        vm = eval_critic(model, val_loader, args.gamma, device)
        print(
            f"[Critic Ep {ep:02d}] ({time.perf_counter()-t0:.1f}s) tr_loss={loss_sum/max(1,n_b):.4f} | "
            f"Val mse={vm['mse']:.4f} EV={vm['explained_var']:.4f} AUC={vm['win_auc']:.4f} Acc={vm['win_acc']*100:.1f}%",
            flush=True,
        )
        if vm["mse"] < best_mse:
            best_mse = vm["mse"]
            best_val = dict(vm)
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.value_head.state_dict().items()})

    model.value_head.load_state_dict(best_state)
    tm = eval_critic(model, test_loader, args.gamma, device)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "bc_ckpt": args.bc_ckpt,
            "gamma": args.gamma,
            "value_head_state": best_state,
            "val_metrics": best_val,
            "test_metrics": tm,
        },
        out_p,
    )
    (out_p.with_suffix(".json")).write_text(
        json.dumps({"bc_ckpt": args.bc_ckpt, "gamma": args.gamma, "val": best_val, "test": tm}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[Critic Pretrain] Saved {out_p} | Held-Out Test: mse={tm['mse']:.4f} "
        f"EV={tm['explained_var']:.4f} AUC={tm['win_auc']:.4f} Acc={tm['win_acc']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
