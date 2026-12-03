"""Four-phase Held-Out 5han Test Diagnostic (Top-1 / Top-3 / NLL / KL).

Decomposes the locked 4-match Held-Out Test split (N=5,011 verified decisions) using raw
.ttrm board grids (preserving cell value 8 = garbage blocks, which schema-v3 binarized away):
  1. Opener           : piece_idx < 35
  2. Clean Midgame    : piece_idx >= 35 & incoming == 0 & no garbage rows on board
     (also reports clean_any = incoming == 0 & no garbage rows for transparency)
  3. Garbage Skirmish : incoming > 0 | garbage rows present on board
  4. Crisis           : max_h >= 10 | incoming >= 4

Works seamlessly for both v2 (schema v3) and v3 (schema v4) checkpoints so Step 1 (Before)
and Step 2/4 (After) are measured on the exact same 5,011 decisions and phase masks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import CachedReplayDataset, collate_tetris_batch
from inference import load_model
from parser.tetrio_replay import MultiplayerLeagueParser
from rl_algo.actor_critic import exact_categorical_kl
from split_protocol import read_split_reference, split_with_reference


PHASE_ORDER = [
    ("all", "Overall (All)"),
    ("opener", "초반 오프너 (piece<35)"),
    ("clean_mid", "클린 중반 (piece>=35, inc=0, no_gb)"),
    ("clean_any", "클린 전체 (inc=0, no_gb)"),
    ("garbage_skirmish", "가비지 교전 (inc>0 | has_gb)"),
    ("crisis", "위기 상황 (max_h>=10 | inc>=4)"),
]


def ci95_t(values: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if n == 1:
        return mean, 0.0, 0.0
    std = float(arr.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, std, t_crit * std / math.sqrt(n)


def build_or_load_test_phase_meta(
    data_dir: str,
    split_ref: str,
    meta_cache: str = "data/cache/test_4phase_meta.npz",
    username: str = "5han",
) -> Dict[str, np.ndarray]:
    """Extract exact raw-grid phase metadata for the locked Held-Out Test matches."""
    meta_path = Path(meta_cache)
    ref = read_split_reference(split_ref)
    test_ids = set(ref["splits"]["test"])

    if meta_path.exists():
        with np.load(meta_path, allow_pickle=False) as d:
            if int(d["n_samples"]) == 5011:
                return {k: d[k] for k in d.files}

    paths = sorted(Path(data_dir).glob("*.ttrm"))
    matched_paths = []
    for p in paths:
        # Match ID is either suffix after 'league_' or match_data['id']
        stem_id = p.stem.replace("league_", "")
        if stem_id in test_ids:
            matched_paths.append(p)
    if len(matched_paths) != len(test_ids):
        # Fallback: inspect JSON id field
        matched_paths = []
        for p in paths:
            raw = json.loads(p.read_bytes())
            mid = str(raw.get("id", p.stem))
            if mid in test_ids:
                matched_paths.append(p)
    matched_paths.sort()
    if len(matched_paths) != len(test_ids):
        raise RuntimeError(f"Expected {len(test_ids)} test .ttrm files, found {len(matched_paths)}")

    piece_idx_list: List[int] = []
    round_id_list: List[int] = []
    incoming_list: List[float] = []
    has_gb_list: List[bool] = []
    gb_rows_list: List[int] = []
    max_h_list: List[int] = []
    holes_list: List[int] = []
    b2b_list: List[int] = []
    combo_list: List[int] = []
    target_idx_list: List[int] = []
    opp_has_gb_list: List[bool] = []
    opp_max_h_list: List[int] = []

    for p in matched_paths:
        parser = MultiplayerLeagueParser(json.loads(p.read_bytes()), target_username=username, strict=False)
        samples = parser.parse_match()
        cur_round = None
        p_counter = 0
        for s in samples:
            if s.round_id != cur_round:
                cur_round = s.round_id
                p_counter = 0
            grid = np.asarray(s.board.grid, dtype=np.uint8)  # [40, 10], 0=empty, 1..7=piece, 8=garbage
            opp_grid = np.asarray(s.opp_board.grid, dtype=np.uint8)
            occ = grid != 0
            row_any = occ.any(axis=1)
            max_h = int(np.where(row_any)[0][-1] + 1) if row_any.any() else 0
            gb_mask = grid == 8
            gb_rows = int(gb_mask.any(axis=1).sum())
            has_gb = gb_rows > 0

            # Covered empty cells (holes)
            above = np.cumsum(occ[::-1], axis=0)[::-1] > 0
            holes = int((above & (~occ)).sum())

            opp_occ = opp_grid != 0
            opp_row_any = opp_occ.any(axis=1)
            opp_max_h = int(np.where(opp_row_any)[0][-1] + 1) if opp_row_any.any() else 0
            opp_has_gb = bool((opp_grid == 8).any())

            piece_idx_list.append(p_counter)
            round_id_list.append(int(s.round_id))
            incoming_list.append(float(s.incoming_garbage))
            has_gb_list.append(has_gb)
            gb_rows_list.append(gb_rows)
            max_h_list.append(max_h)
            holes_list.append(holes)
            b2b_list.append(int(s.b2b))
            combo_list.append(int(s.combo))
            target_idx_list.append(int(s.target_candidate_idx))
            opp_has_gb_list.append(opp_has_gb)
            opp_max_h_list.append(opp_max_h)
            p_counter += 1

    meta = {
        "n_samples": np.int64(len(piece_idx_list)),
        "piece_idx": np.asarray(piece_idx_list, dtype=np.int32),
        "round_id": np.asarray(round_id_list, dtype=np.int32),
        "incoming": np.asarray(incoming_list, dtype=np.float32),
        "has_board_garbage": np.asarray(has_gb_list, dtype=np.bool_),
        "garbage_rows": np.asarray(gb_rows_list, dtype=np.int32),
        "max_h": np.asarray(max_h_list, dtype=np.int32),
        "holes": np.asarray(holes_list, dtype=np.int32),
        "b2b": np.asarray(b2b_list, dtype=np.int32),
        "combo": np.asarray(combo_list, dtype=np.int32),
        "target_idx": np.asarray(target_idx_list, dtype=np.int64),
        "opp_has_garbage": np.asarray(opp_has_gb_list, dtype=np.bool_),
        "opp_max_h": np.asarray(opp_max_h_list, dtype=np.int32),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(meta_path, **meta)
    return meta


def build_phase_masks(meta: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    n = len(meta["piece_idx"])
    pidx = meta["piece_idx"]
    inc = meta["incoming"]
    has_gb = meta["has_board_garbage"]
    mh = meta["max_h"]
    return {
        "all": np.ones(n, dtype=bool),
        "opener": pidx < 35,
        "clean_mid": (pidx >= 35) & (inc <= 0.0) & (~has_gb),
        "clean_any": (inc <= 0.0) & (~has_gb),
        "garbage_skirmish": (inc > 0.0) | has_gb,
        "crisis": (mh >= 10) | (inc >= 4.0),
    }


@torch.inference_mode()
def evaluate_model_4phase(
    model,
    test_loader: DataLoader,
    masks: Dict[str, np.ndarray],
    device: torch.device,
    ref_model=None,
    expected_targets: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """Compute per-sample Top-1, Top-3, NLL, and optional KL_bc, then aggregate by phase."""
    model.eval()
    if ref_model is not None:
        ref_model.eval()

    c1_all, c3_all, nll_all, kl_all, tgt_all = [], [], [], [], []
    for batch in test_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        target = batch.pop("target_idx")
        logits = model(**batch)["logits"]
        mask = batch["cand_mask"]
        safe = logits.masked_fill(~mask, -1e9)
        log_p = F.log_softmax(safe, dim=-1)
        nll = F.nll_loss(log_p, target, reduction="none")
        c1 = (logits.argmax(dim=-1) == target).float()
        k3 = min(3, logits.shape[-1])
        c3 = (logits.topk(k3, dim=-1).indices == target[:, None]).any(dim=-1).float()

        c1_all.append(c1.cpu().numpy())
        c3_all.append(c3.cpu().numpy())
        nll_all.append(nll.cpu().numpy())
        tgt_all.append(target.cpu().numpy())

        if ref_model is not None:
            ref_logits = ref_model(**batch)["logits"]
            kl = exact_categorical_kl(logits, ref_logits, mask)
            kl_all.append(kl.cpu().numpy())

    c1_vec = np.concatenate(c1_all)
    c3_vec = np.concatenate(c3_all)
    nll_vec = np.concatenate(nll_all)
    tgt_vec = np.concatenate(tgt_all)
    kl_vec = np.concatenate(kl_all) if kl_all else None

    if expected_targets is not None:
        if len(tgt_vec) != len(expected_targets) or not np.array_equal(tgt_vec, expected_targets):
            raise RuntimeError(
                f"Test sample ordering mismatch! loader={len(tgt_vec)} vs meta={len(expected_targets)}"
            )

    res = {}
    for pkey, _ in PHASE_ORDER:
        m = masks[pkey]
        cnt = int(m.sum())
        entry = {
            "count": cnt,
            "share": cnt / max(1, len(c1_vec)),
            "top1": float(c1_vec[m].mean()) if cnt else float("nan"),
            "top3": float(c3_vec[m].mean()) if cnt else float("nan"),
            "nll": float(nll_vec[m].mean()) if cnt else float("nan"),
        }
        if kl_vec is not None:
            entry["kl_bc"] = float(kl_vec[m].mean()) if cnt else float("nan")
        res[pkey] = entry
    return res


def load_test_loader(data_dir: str, split_ref: str, cache_dir: str = "data/cache", batch_size: int = 128):
    paths = sorted(Path(data_dir).glob("*.ttrm"))
    ds = CachedReplayDataset(paths, cache_dir=cache_dir, username="5han")
    ds.sources = [{"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    ref = read_split_reference(split_ref)
    indices, _ = split_with_reference(ds, ref, "5han")
    return DataLoader(Subset(ds, indices["test"]), batch_size=batch_size, shuffle=False, collate_fn=collate_tetris_batch, num_workers=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--split-ref", default="runs/5han/v3/spatial_seed42/config.json")
    p.add_argument("--bc-ckpt", default="runs/stage2_bc_expanded/best.pt")
    p.add_argument("--rl-root", default="runs/rl_expanded")
    p.add_argument("--ckpt-name", default="last.pt", choices=["last.pt", "best.pt"])
    p.add_argument("--extra-models", nargs="*", default=[], help="Optional label=path pairs to evaluate")
    p.add_argument("--skip-rl", action="store_true")
    p.add_argument("--output-dir", default="results/v2_baseline")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = build_or_load_test_phase_meta(args.data_dir, args.split_ref)
    masks = build_phase_masks(meta)
    print(f"[4-Phase] Loaded ground-truth raw-grid phase metadata for N={int(meta['n_samples'])} held-out test decisions:")
    for pkey, plabel in PHASE_ORDER:
        cnt = int(masks[pkey].sum())
        print(f"  - {pkey:18s} ({plabel}): N={cnt:4d} ({cnt/len(meta['piece_idx'])*100:5.1f}%)")

    test_loader = load_test_loader(args.data_dir, args.split_ref, cache_dir=args.cache_dir)
    ref_bc = load_model(args.bc_ckpt, device=device)

    targets: List[Tuple[str, str, Path]] = [
        ("pure_bc_scratch", "seed42", Path("runs/5han/v3/spatial_seed42/best.pt")),
        ("stage1_base", "seed42", Path("runs/5han/v29/archive_pretrain_seed42/best.pt")),
        ("stage2_bc", "seed42", Path(args.bc_ckpt)),
    ]
    for item in args.extra_models:
        lbl, pstr = item.split("=", 1)
        targets.append((lbl, "seed42", Path(pstr)))

    if not args.skip_rl:
        rl_root = Path(args.rl_root)
        for cond in ("ppo_beta0", "ppo_beta0.02", "ppo_beta0.08", "ppo_beta0.25", "grpo_beta0.08"):
            for s in (42, 100, 2026):
                cp = rl_root / f"{cond}_seed{s}" / args.ckpt_name
                if cp.exists():
                    targets.append((cond, f"seed{s}", cp))

    per_run = []
    for gkey, slabel, cp in targets:
        if not cp.exists():
            continue
        model = load_model(str(cp), device=device)
        phases = evaluate_model_4phase(
            model, test_loader, masks, device, ref_model=ref_bc, expected_targets=meta["target_idx"]
        )
        per_run.append({"group": gkey, "seed": slabel, "ckpt": str(cp), "phases": phases})
        print(
            f"[4-Phase] {gkey:18s} {slabel:8s} | All={phases['all']['top1']*100:5.2f}% ({phases['all']['nll']:.4f}) | "
            f"Open={phases['opener']['top1']*100:5.2f}% | ClnMid={phases['clean_mid']['top1']*100:5.2f}% | "
            f"GbSkrm={phases['garbage_skirmish']['top1']*100:5.2f}% | Crisis={phases['crisis']['top1']*100:5.2f}%",
            flush=True,
        )

    # Group aggregation across seeds
    grouped = {}
    for gkey in dict.fromkeys(r["group"] for r in per_run):
        runs = [r for r in per_run if r["group"] == gkey]
        g_entry = {"n_seeds": len(runs), "phases": {}}
        for pkey, _ in PHASE_ORDER:
            p_entry = {"count": runs[0]["phases"][pkey]["count"], "share": runs[0]["phases"][pkey]["share"]}
            for mk in ("top1", "top3", "nll", "kl_bc"):
                vals = [r["phases"][pkey][mk] for r in runs if mk in r["phases"][pkey]]
                if vals:
                    mean, std, ci = ci95_t(vals)
                    p_entry[mk] = {"mean": mean, "std": std, "ci95": ci}
            g_entry["phases"][pkey] = p_entry
        grouped[gkey] = g_entry

    payload = {
        "n_test_samples": int(meta["n_samples"]),
        "phase_counts": {pk: int(masks[pk].sum()) for pk, _ in PHASE_ORDER},
        "per_run": per_run,
        "grouped": grouped,
    }
    (out_dir / "four_phase_diagnostic.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown tables: Top-1, Top-3, NLL across phases
    lines = [
        "# Held-Out 5han Test 4-Phase Diagnostic (N=5,011 verified decisions)",
        "",
        "## Phase Definitions & Sample Counts (Raw `.ttrm` Grid with Garbage Cell `8`)",
        "",
        "| Phase Key | Description | Samples (N) | Share (%) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for pk, plbl in PHASE_ORDER:
        cnt = int(masks[pk].sum())
        lines.append(f"| `{pk}` | {plbl} | {cnt} | {cnt/int(meta['n_samples'])*100:.1f}% |")

    lines.extend([
        "",
        "## Top-1 Accuracy (%) by Phase",
        "",
        "| Model | Seeds | Overall | Opener (`<35`) | Clean Mid (`>=35, clean`) | Clean Any (`clean`) | Garbage Skirmish | Crisis (`h>=10 or inc>=4`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gkey, g in grouped.items():
        row = [f"`{gkey}`", str(g["n_seeds"])]
        for pk, _ in PHASE_ORDER:
            v = g["phases"][pk]["top1"]
            row.append(f"{v['mean']*100:.2f}" if g["n_seeds"] == 1 else f"{v['mean']*100:.2f} ± {v['ci95']*100:.2f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "## Top-3 Accuracy (%) by Phase",
        "",
        "| Model | Seeds | Overall | Opener (`<35`) | Clean Mid (`>=35, clean`) | Clean Any (`clean`) | Garbage Skirmish | Crisis (`h>=10 or inc>=4`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gkey, g in grouped.items():
        row = [f"`{gkey}`", str(g["n_seeds"])]
        for pk, _ in PHASE_ORDER:
            v = g["phases"][pk]["top3"]
            row.append(f"{v['mean']*100:.2f}" if g["n_seeds"] == 1 else f"{v['mean']*100:.2f} ± {v['ci95']*100:.2f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "## Negative Log-Likelihood (NLL ↓) by Phase",
        "",
        "| Model | Seeds | Overall | Opener (`<35`) | Clean Mid (`>=35, clean`) | Clean Any (`clean`) | Garbage Skirmish | Crisis (`h>=10 or inc>=4`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gkey, g in grouped.items():
        row = [f"`{gkey}`", str(g["n_seeds"])]
        for pk, _ in PHASE_ORDER:
            v = g["phases"][pk]["nll"]
            row.append(f"{v['mean']:.4f}" if g["n_seeds"] == 1 else f"{v['mean']:.4f} ± {v['ci95']:.4f}")
        lines.append("| " + " | ".join(row) + " |")

    (out_dir / "four_phase_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[4-Phase] Saved diagnostic JSON & Markdown to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
