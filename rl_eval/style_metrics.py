"""Quantitative playstyle metrics: 5-distribution JS Divergence & Style Turing Classifier."""
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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


# ---------------------------------------------------------------------------
# Step 3: Season 2 X+ Playstyle Metrics & Nonlinear Turing Test Suite
# ---------------------------------------------------------------------------
SURGE_H_BINS = np.array([0, 6, 10, 14, 41], dtype=np.float64)
SURGE_SIZE_BINS = np.array([4, 6, 8, 11, 100], dtype=np.float64)
BURST4_BINS = np.array([0, 5, 9, 13, 17, 200], dtype=np.float64)


def _bin_index(val: float, edges: np.ndarray) -> int:
    idx = int(np.searchsorted(edges, val, side="right")) - 1
    return min(max(idx, 0), len(edges) - 2)


def _records_from_v4_shard(d: dict, idxs: np.ndarray) -> List[tuple]:
    """Convert one round in a schema-v4 .npz shard into exact 16-tuple step_records."""
    offsets = d["offsets"]
    target_idx = d["target_idx"]
    cand_features = d["cand_features"]
    cand_hold = d["cand_hold_used"]
    cand_x = d["cand_x"]
    cand_piece = d["cand_piece"]
    state_f = d["state_features"]
    inc_arr = d["incoming_garbage"]
    boards = d["board"]
    opp_h_raw = d["opp_max_h_raw"]
    tgt_gb_clr = d["target_garbage_cleared"]
    tgt_surge = d["target_surge_attack"]
    tgt_cancel = d["target_cancel_amount"]
    tgt_tank = d["target_will_tank"]
    tgt_cblock = d["target_combo_blocked"]

    recs = []
    for k_i, i in enumerate(idxs):
        g = int(offsets[i]) + int(target_idx[i])
        cf = cand_features[g]
        cleared = int(round(cf[0] * 4.0))
        spin_v = float(cf[1])
        spin_code = 2 if spin_v >= 0.75 else (1 if spin_v >= 0.25 else 0)
        raw_atk = int(round(cf[4] * 20.0))
        b2b_before = int(round(float(state_f[i, 1]) * 20.0))
        # Next B2B from next step in same round if available, else approximate from cf[2]
        if k_i + 1 < len(idxs):
            next_b2b = int(round(float(state_f[idxs[k_i + 1], 1]) * 20.0))
        else:
            next_b2b = (b2b_before + 1) if (cf[2] > 0.5 and cleared > 0) else (0 if cleared > 0 else b2b_before)

        b = boards[i, 0]
        row_any = b.any(axis=1)
        own_h_before = int(np.where(row_any)[0][-1] + 1) if row_any.any() else 0
        opp_h_before = int(round(float(opp_h_raw[i])))
        inc_before = int(round(float(inc_arr[i, 0]) * 40.0))
        surge_atk = int(tgt_surge[i])
        canceled = int(round(float(tgt_cancel[i])))
        cblocked = int(round(float(tgt_cblock[i])))
        tanked = int(round(float(tgt_tank[i])))
        gb_clr = int(tgt_gb_clr[i])
        held = int(cand_hold[g, 0] > 0.5)
        px = int(cand_x[g])
        pid = int(cand_piece[g])

        recs.append((
            b2b_before, next_b2b, raw_atk, surge_atk, own_h_before, opp_h_before,
            inc_before, canceled, cblocked, tanked, cleared, spin_code,
            gb_clr, held, px, pid,
        ))
    return recs


def _summarize_round_xplus(step_records: List[tuple]) -> dict:
    """Compute Season 2 X+ tactical stats & 32-dim round vector from compact 16-tuple step_records."""
    n = len(step_records)
    clear_idx = {k: i for i, k in enumerate(CLEAR_KEYS)}
    clear_counts = np.zeros(len(CLEAR_KEYS), dtype=np.float64)
    opener35_cols = np.zeros(10, dtype=np.float64)
    surge_own_h_hist = np.zeros(len(SURGE_H_BINS) - 1, dtype=np.float64)
    surge_opp_h_hist = np.zeros(len(SURGE_H_BINS) - 1, dtype=np.float64)
    surge_size_hist = np.zeros(len(SURGE_SIZE_BINS) - 1, dtype=np.float64)
    skirmish_hist = np.zeros(3, dtype=np.float64)  # [cancel, combo_block, tank_downstack]

    b2b_ge4_clears = 0
    b2b_ge4_kept = 0
    b2b_ge4_turns = 0
    surge_own_hs, surge_opp_hs, surge_sizes, surge_win_extras = [], [], [], []
    tank_dig_hits = 0
    tank_events = 0

    holds = lines = raw_atk_sum = 0
    h_sum = 0.0
    max_b2b = 0
    op35_holds = op35_atk = op35_tspin = op35_tet = 0
    op35_n = min(35, n)

    raw_atks = [r[2] for r in step_records]
    surge_atks = [r[3] for r in step_records]

    # Sliding 4-piece max burst
    if n >= 4:
        burst4_max = max(sum(raw_atks[i : i + 4]) for i in range(n - 3))
    else:
        burst4_max = sum(raw_atks)

    for i, r in enumerate(step_records):
        (
            b2b_before, next_b2b, raw_atk, surge_atk, own_h, opp_h,
            inc, canceled, cblocked, tanked, cleared, spin_code,
            gb_clr, held, px, pid,
        ) = r
        holds += held
        lines += cleared
        raw_atk_sum += raw_atk
        h_sum += own_h
        if b2b_before > max_b2b:
            max_b2b = b2b_before
        if next_b2b > max_b2b:
            max_b2b = next_b2b

        if cleared > 0:
            if spin_code == 2:
                ck = f"TSpin-{min(cleared, 3)}"
            elif spin_code == 1:
                ck = f"Mini-{min(cleared, 3)}"
            else:
                ck = f"Line-{min(cleared, 4)}"
            if own_h <= cleared and raw_atk >= 5 and cleared <= 4 and spin_code == 0 and raw_atk - cleared >= 4:
                ck = "PC"
            clear_counts[clear_idx[ck]] += 1

        if i < 35:
            if 0 <= px < 10:
                opener35_cols[px] += 1
            op35_holds += held
            op35_atk += raw_atk
            if cleared > 0 and spin_code == 2:
                op35_tspin += 1
            if cleared >= 4 and spin_code == 0:
                op35_tet += 1

        # 1. B2B retention (B2B >= 4)
        if b2b_before >= 4:
            b2b_ge4_turns += 1
            if cleared > 0:
                b2b_ge4_clears += 1
                if next_b2b > 0:
                    b2b_ge4_kept += 1

        # 2 & 3. Conditional Surge release profile + +-3 window non-surge burst
        if surge_atk > 0:
            surge_own_h_hist[_bin_index(own_h, SURGE_H_BINS)] += 1
            surge_opp_h_hist[_bin_index(opp_h, SURGE_H_BINS)] += 1
            surge_size_hist[_bin_index(surge_atk, SURGE_SIZE_BINS)] += 1
            surge_own_hs.append(float(own_h))
            surge_opp_hs.append(float(opp_h))
            surge_sizes.append(float(surge_atk))
            lo, hi = max(0, i - 3), min(n, i + 4)
            extra = sum(max(0, raw_atks[j] - surge_atks[j]) for j in range(lo, hi))
            surge_win_extras.append(float(extra))

        # 4. Garbage skirmish tactical response (incoming >= 4)
        if inc >= 4:
            if canceled >= 2:
                skirmish_hist[0] += 1  # active cancel / counterspike
            elif cblocked > 0 or cleared > 0:
                skirmish_hist[1] += 1  # combo blocking
            else:
                skirmish_hist[2] += 1  # tank & downstack
                tank_events += 1
                if any(step_records[j][12] > 0 for j in range(i + 1, min(n, i + 4))):
                    tank_dig_hits += 1

    pcs = max(1.0, float(n))
    c_share = clear_counts / max(1.0, clear_counts.sum())
    sk_tot = skirmish_hist.sum()
    p_sk = skirmish_hist / max(1.0, sk_tot)
    b2b_ret = (b2b_ge4_kept / b2b_ge4_clears) if b2b_ge4_clears > 0 else 0.5

    vec32 = np.concatenate([
        c_share,
        np.array([
            holds / pcs,
            lines / pcs,
            raw_atk_sum / pcs,
            (h_sum / pcs) / 20.0,
            min(max_b2b, 20) / 20.0,
            b2b_ret,
            b2b_ge4_turns / pcs,
            len(surge_sizes) / pcs,
            (float(np.mean(surge_own_hs)) / 20.0) if surge_own_hs else 0.0,
            (float(np.mean(surge_opp_hs)) / 20.0) if surge_opp_hs else 0.0,
            (float(np.mean(surge_sizes)) / 12.0) if surge_sizes else 0.0,
            min(burst4_max, 25) / 20.0,
            (float(np.mean(surge_win_extras)) / 12.0) if surge_win_extras else 0.0,
            sk_tot / pcs,
            p_sk[0],
            p_sk[1],
            p_sk[2],
            op35_holds / max(1, op35_n),
            op35_atk / max(1, op35_n),
            op35_tspin / max(1, op35_n),
            op35_tet / max(1, op35_n),
        ], dtype=np.float64),
    ])

    return {
        "pieces": n,
        "holds": holds,
        "raw_atk": raw_atk_sum,
        "clear_counts": clear_counts,
        "opener35_cols": opener35_cols,
        "surge_own_h_hist": surge_own_h_hist,
        "surge_opp_h_hist": surge_opp_h_hist,
        "surge_size_hist": surge_size_hist,
        "surge_own_hs": surge_own_hs,
        "surge_opp_hs": surge_opp_hs,
        "surge_sizes": surge_sizes,
        "surge_win_extras": surge_win_extras,
        "burst4_max": float(burst4_max),
        "b2b_ge4_clears": b2b_ge4_clears,
        "b2b_ge4_kept": b2b_ge4_kept,
        "b2b_ge4_turns": b2b_ge4_turns,
        "skirmish_hist": skirmish_hist,
        "tank_events": tank_events,
        "tank_dig_hits": tank_dig_hits,
        "vec32": vec32,
    }


def _aggregate_xplus_rounds(round_summaries: List[dict], well_totals: np.ndarray) -> dict:
    clear_totals = np.zeros(len(CLEAR_KEYS), dtype=np.float64)
    opener35_cols = np.zeros(10, dtype=np.float64)
    surge_own_h_hist = np.zeros(len(SURGE_H_BINS) - 1, dtype=np.float64)
    surge_opp_h_hist = np.zeros(len(SURGE_H_BINS) - 1, dtype=np.float64)
    surge_size_hist = np.zeros(len(SURGE_SIZE_BINS) - 1, dtype=np.float64)
    burst4_hist = np.zeros(len(BURST4_BINS) - 1, dtype=np.float64)
    skirmish_hist = np.zeros(3, dtype=np.float64)

    all_s_own, all_s_opp, all_s_sz, all_s_ext, all_b4 = [], [], [], [], []
    b2b_clears = b2b_kept = b2b_turns = tank_ev = tank_dig = total_moves = total_holds = total_atk = 0
    vecs = []

    for rs in round_summaries:
        clear_totals += rs["clear_counts"]
        opener35_cols += rs["opener35_cols"]
        surge_own_h_hist += rs["surge_own_h_hist"]
        surge_opp_h_hist += rs["surge_opp_h_hist"]
        surge_size_hist += rs["surge_size_hist"]
        burst4_hist[_bin_index(rs["burst4_max"], BURST4_BINS)] += 1
        skirmish_hist += rs["skirmish_hist"]

        all_s_own.extend(rs["surge_own_hs"])
        all_s_opp.extend(rs["surge_opp_hs"])
        all_s_sz.extend(rs["surge_sizes"])
        all_s_ext.extend(rs["surge_win_extras"])
        all_b4.append(rs["burst4_max"])
        b2b_clears += rs["b2b_ge4_clears"]
        b2b_kept += rs["b2b_ge4_kept"]
        b2b_turns += rs["b2b_ge4_turns"]
        tank_ev += rs["tank_events"]
        tank_dig += rs["tank_dig_hits"]
        total_moves += rs["pieces"]
        total_holds += rs["holds"]
        total_atk += rs["raw_atk"]
        if rs["pieces"] >= 15:
            vecs.append(rs["vec32"])

    sk_sum = max(1.0, skirmish_hist.sum())
    return {
        "rounds": len(vecs),
        "moves": total_moves,
        "hold_rate": total_holds / max(1, total_moves),
        "mean_app": total_atk / max(1, total_moves),
        "b2b_retention_rate": b2b_kept / max(1, b2b_clears),
        "b2b_ge4_share": b2b_turns / max(1, total_moves),
        "surge_count": len(all_s_sz),
        "surge_own_h_mean": float(np.mean(all_s_own)) if all_s_own else 0.0,
        "surge_opp_h_mean": float(np.mean(all_s_opp)) if all_s_opp else 0.0,
        "surge_size_mean": float(np.mean(all_s_sz)) if all_s_sz else 0.0,
        "burst4_max_mean": float(np.mean(all_b4)) if all_b4 else 0.0,
        "surge_window_extra_mean": float(np.mean(all_s_ext)) if all_s_ext else 0.0,
        "skirmish_cancel_rate": float(skirmish_hist[0] / sk_sum),
        "skirmish_cblock_rate": float(skirmish_hist[1] / sk_sum),
        "skirmish_tank_rate": float(skirmish_hist[2] / sk_sum),
        "tank_downstack_rate": tank_dig / max(1, tank_ev),
        "clear_counts": clear_totals,
        "opener35_cols": opener35_cols,
        "surge_own_h_hist": surge_own_h_hist,
        "surge_opp_h_hist": surge_opp_h_hist,
        "surge_size_hist": surge_size_hist,
        "burst4_hist": burst4_hist,
        "skirmish_hist": skirmish_hist,
        "well_counts_ref": well_totals,
        "round_xplus_vectors": np.asarray(vecs, dtype=np.float64) if vecs else np.zeros((0, 32)),
    }


def extract_5han_xplus_reference(
    cache_v4_dir: str = "data/cache_v4",
    match_ids: List[str] = None,
) -> dict:
    """Extract Season 2 X+ playstyle reference profile from schema-v4 cached 5han matches."""
    npz_files = sorted(Path(cache_v4_dir).glob("league_*-5han-v4-*.npz"))
    by_match = {}
    for f in npz_files:
        m = f.name.split("-5han-")[0].replace("league_", "")
        by_match[m] = f
    selected = {m: p for m, p in by_match.items() if (match_ids is None or m in set(match_ids))}

    round_summaries = []
    well_totals = np.zeros(10, dtype=np.float64)
    for m, path in sorted(selected.items()):
        with np.load(path, allow_pickle=False) as archive:
            d = {k: archive[k] for k in archive.files}
        if "round_ids" not in d or len(d["offsets"]) <= 1:
            continue
        boards = d["board"]
        for b in boards[:, 0]:
            col_h = np.where(b.any(axis=0), 40 - np.argmax(b[::-1], axis=0), 0)
            if col_h.max() >= 4:
                mn = col_h.min()
                mins = np.where(col_h == mn)[0]
                if len(mins) == 1:
                    well_totals[int(mins[0])] += 1

        round_ids = d["round_ids"]
        for rid in np.unique(round_ids):
            idxs = np.where(round_ids == rid)[0]
            if len(idxs) < 15:
                continue
            recs = _records_from_v4_shard(d, idxs)
            round_summaries.append(_summarize_round_xplus(recs))

    out = _aggregate_xplus_rounds(round_summaries, well_totals)
    out["matches"] = len(selected)
    return out


def aggregate_episode_xplus_style(completed_infos: List[dict]) -> dict:
    """Aggregate Season 2 X+ tactical metrics from simulated 1v1 episode telemetry."""
    round_summaries = []
    well_totals = np.zeros(10, dtype=np.float64)
    for info in completed_infos:
        tel = info["agent_telemetry"]
        well_totals += np.asarray(tel["well_counts"], dtype=np.float64)
        recs = tel.get("step_records", [])
        if len(recs) >= 15:
            round_summaries.append(_summarize_round_xplus(recs))
    return _aggregate_xplus_rounds(round_summaries, well_totals)


def compute_xplus_divergence(ai_xplus: dict, ref_xplus: dict) -> dict:
    """Compute Season 2 X+ playstyle divergence (well_counts demoted to reference-only)."""
    js_clear = js_divergence_base2(ai_xplus["clear_counts"], ref_xplus["clear_counts"])
    js_opener35 = js_divergence_base2(ai_xplus["opener35_cols"], ref_xplus["opener35_cols"])
    js_surge_own = js_divergence_base2(ai_xplus["surge_own_h_hist"], ref_xplus["surge_own_h_hist"])
    js_surge_opp = js_divergence_base2(ai_xplus["surge_opp_h_hist"], ref_xplus["surge_opp_h_hist"])
    js_surge_sz = js_divergence_base2(ai_xplus["surge_size_hist"], ref_xplus["surge_size_hist"])
    js_surge_profile = float(np.mean([js_surge_own, js_surge_opp, js_surge_sz]))
    js_burst4 = js_divergence_base2(ai_xplus["burst4_hist"], ref_xplus["burst4_hist"])
    js_skirmish = js_divergence_base2(ai_xplus["skirmish_hist"], ref_xplus["skirmish_hist"])
    js_well_ref = js_divergence_base2(ai_xplus["well_counts_ref"], ref_xplus["well_counts_ref"])

    return {
        "js_clear": js_clear,
        "js_opener35": js_opener35,
        "js_surge_profile": js_surge_profile,
        "js_surge_own_h": js_surge_own,
        "js_surge_opp_h": js_surge_opp,
        "js_surge_size": js_surge_sz,
        "js_burst4": js_burst4,
        "js_skirmish": js_skirmish,
        "js_well_ref": js_well_ref,
        "js_xplus_mean": float(np.mean([js_clear, js_opener35, js_surge_profile, js_burst4, js_skirmish])),
        "b2b_retention_ai": ai_xplus["b2b_retention_rate"],
        "b2b_retention_ref": ref_xplus["b2b_retention_rate"],
        "b2b_retention_diff": abs(ai_xplus["b2b_retention_rate"] - ref_xplus["b2b_retention_rate"]),
        "surge_own_h_ai": ai_xplus["surge_own_h_mean"],
        "surge_opp_h_ai": ai_xplus["surge_opp_h_mean"],
        "surge_size_ai": ai_xplus["surge_size_mean"],
        "burst4_max_ai": ai_xplus["burst4_max_mean"],
        "surge_win_extra_ai": ai_xplus["surge_window_extra_mean"],
        "skirmish_cancel_ai": ai_xplus["skirmish_cancel_rate"],
        "skirmish_cblock_ai": ai_xplus["skirmish_cblock_rate"],
        "skirmish_tank_ai": ai_xplus["skirmish_tank_rate"],
        "tank_dig_rate_ai": ai_xplus["tank_downstack_rate"],
    }


def compute_turing_suite(ai_vectors: np.ndarray, ref_vectors: np.ndarray, seed: int = 42) -> dict:
    """Linear (LR) + Nonlinear (RandomForest, GradientBoosting) 5-fold CV Style Turing suite."""
    n = min(len(ai_vectors), len(ref_vectors))
    if n < 20:
        return {"turing_lr": float("nan"), "turing_rf": float("nan"), "turing_gb": float("nan"), "turing_mean": float("nan")}
    rng = np.random.default_rng(seed)
    idx_ai = rng.choice(len(ai_vectors), size=n, replace=False)
    idx_ref = rng.choice(len(ref_vectors), size=n, replace=False)
    X = np.vstack([ai_vectors[idx_ai], ref_vectors[idx_ref]])
    y = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    models = {
        "turing_lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5, random_state=seed)),
        "turing_rf": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "turing_gb": GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, random_state=seed),
    }
    out = {}
    for k, clf in models.items():
        out[k] = float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="accuracy")))
    out["turing_mean"] = float(np.mean([out["turing_lr"], out["turing_rf"], out["turing_gb"]]))
    return out
