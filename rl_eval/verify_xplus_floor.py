"""Verify Step 3 Season 2 X+ reference metrics & Human-vs-Human Floor (LR / RF / GB)."""
import json
from pathlib import Path

from rl_eval.style_metrics import (
    compute_turing_suite,
    compute_xplus_divergence,
    extract_5han_xplus_reference,
)
from split_protocol import read_split_reference


def main():
    ref_split = read_split_reference("runs/5han/v3/spatial_seed42/config.json")
    held_ids = ref_split["splits"]["validation"] + ref_split["splits"]["test"]
    all_files = sorted(Path("data/cache_v4").glob("league_*-5han-v4-*.npz"))
    all_ids = sorted({p.name.split("-5han-")[0].replace("league_", "") for p in all_files})
    train_ids = [m for m in all_ids if m not in set(held_ids)]

    all_ref = extract_5han_xplus_reference("data/cache_v4")
    train_ref = extract_5han_xplus_reference("data/cache_v4", match_ids=train_ids)
    held_ref = extract_5han_xplus_reference("data/cache_v4", match_ids=held_ids)

    div = compute_xplus_divergence(held_ref, train_ref)
    turing = compute_turing_suite(held_ref["round_xplus_vectors"], train_ref["round_xplus_vectors"])

    summary = {
        "all_5han": {
            "matches": all_ref["matches"],
            "rounds": all_ref["rounds"],
            "moves": all_ref["moves"],
            "mean_app": all_ref["mean_app"],
            "hold_rate": all_ref["hold_rate"],
            "b2b_retention_rate": all_ref["b2b_retention_rate"],
            "b2b_ge4_share": all_ref["b2b_ge4_share"],
            "surge_count": all_ref["surge_count"],
            "surge_own_h_mean": all_ref["surge_own_h_mean"],
            "surge_opp_h_mean": all_ref["surge_opp_h_mean"],
            "surge_size_mean": all_ref["surge_size_mean"],
            "burst4_max_mean": all_ref["burst4_max_mean"],
            "surge_window_extra_mean": all_ref["surge_window_extra_mean"],
            "skirmish_cancel_rate": all_ref["skirmish_cancel_rate"],
            "skirmish_cblock_rate": all_ref["skirmish_cblock_rate"],
            "skirmish_tank_rate": all_ref["skirmish_tank_rate"],
            "tank_downstack_rate": all_ref["tank_downstack_rate"],
        },
        "human_floor": {
            "train_matches": len(train_ids),
            "held_matches": len(held_ids),
            "train_rounds": train_ref["rounds"],
            "held_rounds": held_ref["rounds"],
            **div,
            **turing,
        },
    }
    out_p = Path("results/v3_final/xplus_human_floor.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    a = summary["all_5han"]
    h = summary["human_floor"]
    print(f"=== Real 5han Season 2 X+ Profile ({a['matches']} matches, {a['rounds']} rounds, {a['moves']} moves) ===")
    print(f"  RAW APP={a['mean_app']:.3f} | Hold={a['hold_rate']*100:.1f}%")
    print(f"  B2B>=4 retention={a['b2b_retention_rate']*100:.1f}% (B2B>=4 turn share={a['b2b_ge4_share']*100:.1f}%)")
    print(f"  Surge ({a['surge_count']} events): own_h={a['surge_own_h_mean']:.2f}, opp_h={a['surge_opp_h_mean']:.2f}, size={a['surge_size_mean']:.2f}")
    print(f"  Burst: 4-pc max={a['burst4_max_mean']:.2f}, +-3 surge window extra={a['surge_window_extra_mean']:.2f}")
    print(
        f"  Skirmish (inc>=4): cancel={a['skirmish_cancel_rate']*100:.1f}%, "
        f"combo_block={a['skirmish_cblock_rate']*100:.1f}%, tank={a['skirmish_tank_rate']*100:.1f}% "
        f"(dig<=3: {a['tank_downstack_rate']*100:.1f}%)"
    )
    print(f"=== Human-vs-Human Floor (Train {h['train_matches']}m [{h['train_rounds']}r] vs Held-Out {h['held_matches']}m [{h['held_rounds']}r]) ===")
    print(
        f"  JS_xplus={h['js_xplus_mean']:.4f} (clear={h['js_clear']:.4f}, op35={h['js_opener35']:.4f}, "
        f"surge={h['js_surge_profile']:.4f}, burst4={h['js_burst4']:.4f}, skrm={h['js_skirmish']:.4f} | well_ref={h['js_well_ref']:.4f})"
    )
    print(
        f"  Turing Floor: LR={h['turing_lr']*100:.1f}%, RF={h['turing_rf']*100:.1f}%, "
        f"GB={h['turing_gb']*100:.1f}%, Mean={h['turing_mean']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
