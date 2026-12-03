"""Quantitative playstyle metrics: 5-distribution JS Divergence & Style Turing Classifier."""
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLEAR_KEYS = [
    "Line-1", "Line-2", "Line-3", "Line-4",
    "TSpin-1", "TSpin-2", "TSpin-3",
    "Mini-1", "Mini-2", "Mini-3", "PC",
]
HEIGHT_BINS = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 41], dtype=np.float64)
B2B_BINS = np.array([0, 1, 2, 4, 6, 10, 100], dtype=np.float64)


def _normalize_dist(counts: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(counts, dtype=np.float64) + eps
    return arr / arr.sum()


def js_divergence_base2(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    """Normalized Jensen-Shannon Divergence in [0, 1] (base 2)."""
    p = _normalize_dist(p_counts)
    q = _normalize_dist(q_counts)
    return float(jensenshannon(p, q, base=2.0) ** 2)


def _round_feature_vector(
    clear_counts: Dict[str, int],
    well_counts: List[int],
    pieces: int,
    lines: int,
    holds: int,
    attack_sent: float,
    mean_height: float,
    mean_holes: float,
    max_b2b: int,
) -> np.ndarray:
    c_vec = np.array([clear_counts.get(k, 0) for k in CLEAR_KEYS], dtype=np.float64)
    c_vec = c_vec / max(1.0, c_vec.sum())
    w_vec = np.asarray(well_counts, dtype=np.float64)
    w_vec = w_vec / max(1.0, w_vec.sum())
    pcs = max(1.0, float(pieces))
    scalars = np.array([
        holds / pcs,
        lines / pcs,
        attack_sent / pcs,
        mean_height / 20.0,
        mean_holes / 10.0,
        min(max_b2b, 20) / 20.0,
    ], dtype=np.float64)
    return np.concatenate([c_vec, w_vec, scalars])


def extract_5han_reference_style(
    cache_dir: str = "data/cache",
    match_ids: List[str] = None,
) -> dict:
    """Extract real 5han style distributions and per-round feature vectors from cached league shards."""
    npz_files = sorted(Path(cache_dir).glob("league_*-5han-*.npz"))
    by_match = {}
    for f in npz_files:
        if "-observed_" in f.name:
            continue
        m = f.name.split("-5han-")[0].replace("league_", "")
        by_match[m] = f

    if match_ids is not None:
        selected = {m: p for m, p in by_match.items() if m in set(match_ids)}
    else:
        selected = by_match

    clear_totals = np.zeros(len(CLEAR_KEYS), dtype=np.float64)
    well_totals = np.zeros(10, dtype=np.float64)
    height_hist = np.zeros(len(HEIGHT_BINS) - 1, dtype=np.float64)
    b2b_hist = np.zeros(len(B2B_BINS) - 1, dtype=np.float64)
    opener_col_hist = np.zeros(10, dtype=np.float64)

    total_moves = 0
    total_holds = 0
    total_attacks = 0.0
    total_height = 0.0
    round_vectors = []

    clear_idx = {k: i for i, k in enumerate(CLEAR_KEYS)}

    for m, path in sorted(selected.items()):
        d = np.load(path, allow_pickle=False)
        if "target_idx" not in d or "round_ids" not in d:
            continue
        offsets = d["offsets"]
        target_idx = d["target_idx"]
        cand_features = d["cand_features"]
        cand_hold = d["cand_hold_used"]
        cand_x = d["cand_x"]
        boards = d["board"]
        state_f = d["state_features"]
        round_ids = d["round_ids"]

        for rid in np.unique(round_ids):
            idxs = np.where(round_ids == rid)[0]
            if len(idxs) < 15:
                continue
            r_clears = {}
            r_wells = [0] * 10
            r_holds = 0
            r_lines = 0
            r_atk = 0.0
            r_h_sum = 0.0
            r_holes_sum = 0.0
            r_max_b2b = 0

            for step_i, i in enumerate(idxs):
                g = int(offsets[i]) + int(target_idx[i])
                cf = cand_features[g]
                lines = int(round(cf[0] * 4.0))
                spin = float(cf[1])
                atk = float(round(cf[4] * 20.0))
                max_h = float(cf[5] * 40.0)
                holes = float(cf[6] * 400.0)
                b2b = int(round(float(state_f[i, 1]) * 20.0))
                held = int(cand_hold[g, 0] > 0.5)
                px = int(cand_x[g])

                total_moves += 1
                total_holds += held
                total_attacks += atk
                total_height += max_h

                r_holds += held
                r_lines += lines
                r_atk += atk
                r_h_sum += max_h
                r_holes_sum += holes
                if b2b > r_max_b2b:
                    r_max_b2b = b2b

                # Height & B2B histograms
                hb = int(np.searchsorted(HEIGHT_BINS, max_h, side="right")) - 1
                hb = min(max(hb, 0), len(height_hist) - 1)
                height_hist[hb] += 1

                bb = int(np.searchsorted(B2B_BINS, b2b, side="right")) - 1
                bb = min(max(bb, 0), len(b2b_hist) - 1)
                b2b_hist[bb] += 1

                if step_i < 14 and 0 <= px < 10:
                    opener_col_hist[px] += 1

                if lines > 0:
                    if spin >= 0.75:
                        ck = f"TSpin-{min(lines, 3)}"
                    elif spin >= 0.25:
                        ck = f"Mini-{min(lines, 3)}"
                    else:
                        ck = f"Line-{min(lines, 4)}"
                    # Detect PC approximately (afterstate height == 0)
                    if max_h < 0.5:
                        ck = "PC"
                    clear_totals[clear_idx[ck]] += 1
                    r_clears[ck] = r_clears.get(ck, 0) + 1

                b = boards[i, 0]
                col_h = np.where(b.any(axis=0), 40 - np.argmax(b[::-1], axis=0), 0)
                if col_h.max() >= 4:
                    mn = col_h.min()
                    mins = np.where(col_h == mn)[0]
                    if len(mins) == 1:
                        w = int(mins[0])
                        well_totals[w] += 1
                        r_wells[w] += 1

            round_vectors.append(
                _round_feature_vector(
                    r_clears, r_wells, len(idxs), r_lines, r_holds, r_atk,
                    r_h_sum / len(idxs), r_holes_sum / len(idxs), r_max_b2b,
                )
            )

    return {
        "matches": len(selected),
        "rounds": len(round_vectors),
        "moves": total_moves,
        "hold_rate": total_holds / max(1, total_moves),
        "mean_app": total_attacks / max(1, total_moves),
        "mean_height": total_height / max(1, total_moves),
        "clear_counts": clear_totals,
        "well_counts": well_totals,
        "height_hist": height_hist,
        "b2b_hist": b2b_hist,
        "opener_col_hist": opener_col_hist,
        "round_vectors": np.asarray(round_vectors, dtype=np.float64),
    }


def aggregate_episode_style(completed_infos: List[dict]) -> dict:
    """Aggregate 5 style distributions & per-round vectors from simulated 1v1 episodes."""
    clear_totals = np.zeros(len(CLEAR_KEYS), dtype=np.float64)
    well_totals = np.zeros(10, dtype=np.float64)
    height_hist = np.zeros(len(HEIGHT_BINS) - 1, dtype=np.float64)
    b2b_hist = np.zeros(len(B2B_BINS) - 1, dtype=np.float64)
    opener_col_hist = np.zeros(10, dtype=np.float64)
    clear_idx = {k: i for i, k in enumerate(CLEAR_KEYS)}

    total_moves = 0
    total_holds = 0
    total_height = 0.0
    round_vectors = []

    for info in completed_infos:
        tel = info["agent_telemetry"]
        pcs = max(1, tel["pieces"])
        total_moves += pcs
        total_holds += tel["holds"]
        total_height += tel["mean_height"] * pcs

        for k, v in tel["clear_counts"].items():
            if k in clear_idx:
                clear_totals[clear_idx[k]] += v
        well_totals += np.asarray(tel["well_counts"], dtype=np.float64)

        hb = int(np.searchsorted(HEIGHT_BINS, tel["mean_height"], side="right")) - 1
        hb = min(max(hb, 0), len(height_hist) - 1)
        height_hist[hb] += pcs

        bb = int(np.searchsorted(B2B_BINS, tel["max_b2b"], side="right")) - 1
        bb = min(max(bb, 0), len(b2b_hist) - 1)
        b2b_hist[bb] += 1

        for _, _, px, _ in tel["opener_seq"][:14]:
            if 0 <= px < 10:
                opener_col_hist[px] += 1

        if pcs >= 15:
            raw_atk = tel["attack_sent"] + tel["garbage_canceled"]
            round_vectors.append(
                _round_feature_vector(
                    tel["clear_counts"], tel["well_counts"], pcs, tel["lines"],
                    tel["holds"], raw_atk, tel["mean_height"],
                    tel["mean_holes"], tel["max_b2b"],
                )
            )

    return {
        "rounds": len(round_vectors),
        "moves": total_moves,
        "hold_rate": total_holds / max(1, total_moves),
        "mean_height": total_height / max(1, total_moves),
        "clear_counts": clear_totals,
        "well_counts": well_totals,
        "height_hist": height_hist,
        "b2b_hist": b2b_hist,
        "opener_col_hist": opener_col_hist,
        "round_vectors": np.asarray(round_vectors, dtype=np.float64) if round_vectors else np.zeros((0, 27)),
    }


def compute_style_divergence(ai_style: dict, ref_style: dict) -> dict:
    """Compute normalized base-2 JS Divergence across all 5 style facets."""
    js_clear = js_divergence_base2(ai_style["clear_counts"], ref_style["clear_counts"])
    js_well = js_divergence_base2(ai_style["well_counts"], ref_style["well_counts"])
    js_height = js_divergence_base2(ai_style["height_hist"], ref_style["height_hist"])
    js_b2b = js_divergence_base2(ai_style["b2b_hist"], ref_style["b2b_hist"])
    js_opener = js_divergence_base2(ai_style["opener_col_hist"], ref_style["opener_col_hist"])
    # Core style JS averages clear type, well preference, height, opener (4 online comparable facets)
    # plus all-5 average
    return {
        "js_clear": js_clear,
        "js_well": js_well,
        "js_height": js_height,
        "js_b2b": js_b2b,
        "js_opener": js_opener,
        "js_core_mean": float(np.mean([js_clear, js_well, js_opener])),
        "js_all5_mean": float(np.mean([js_clear, js_well, js_height, js_b2b, js_opener])),
        "hold_rate_diff": abs(ai_style["hold_rate"] - ref_style["hold_rate"]),
    }


def compute_turing_accuracy(ai_vectors: np.ndarray, ref_vectors: np.ndarray, seed: int = 42) -> float:
    """5-fold CV binary discriminator accuracy (50% = perfect human-indistinguishable imitation)."""
    n = min(len(ai_vectors), len(ref_vectors))
    if n < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx_ai = rng.choice(len(ai_vectors), size=n, replace=False)
    idx_ref = rng.choice(len(ref_vectors), size=n, replace=False)
    X = np.vstack([ai_vectors[idx_ai], ref_vectors[idx_ref]])
    y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5, random_state=seed))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(np.mean(scores))
