"""Download additional 5han Tetra League replays and check TETR.IO v19 parser compatibility.

Copies existing 40 verified matches from data/5han_augmented/ into data/5han_expanded/
and adds any newly available verified v19 matches without modifying the locked Val/Test split.
"""
import argparse
import json
import shutil
from pathlib import Path

from parser.fetcher import download_replay, fetch_league_replay_ids
from parser.tetrio_replay import MultiplayerLeagueParser


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", default="data/5han_augmented")
    p.add_argument("--out-dir", default="data/5han_expanded")
    p.add_argument("--limit", type=int, default=120)
    p.add_argument("--probe-only", action="store_true", help="Only probe first 3 new matches for v19 compatibility")
    args = p.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = {}
    for src in sorted(base_dir.glob("*.ttrm")):
        mid = src.stem.replace("league_", "")
        existing[mid] = src
        dst = out_dir / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)

    already_in_out = {f.stem.replace("league_", "") for f in out_dir.glob("*.ttrm")}
    recent_ids = fetch_league_replay_ids("5han", limit=args.limit, max_pages=6)
    new_ids = [rid for rid in recent_ids if rid not in already_in_out]
    print(f"[Expand] Existing base={len(existing)}, already in {out_dir}={len(already_in_out)}, new candidates={len(new_ids)}", flush=True)

    if args.probe_only:
        new_ids = new_ids[:3]

    added = 0
    skipped_ver = 0
    skipped_err = 0
    versions = {}

    for idx, rid in enumerate(new_ids, start=1):
        tmp_path = out_dir / f".probe_{rid}.ttrm"
        ok = download_replay(rid, tmp_path)
        if not ok:
            skipped_err += 1
            continue
        try:
            doc = json.loads(tmp_path.read_text(encoding="utf-8"))
            rounds = doc.get("replay", {}).get("rounds", [])
            ver = None
            if rounds and rounds[0]:
                ver = rounds[0][0].get("replay", {}).get("options", {}).get("version")
            versions[str(ver)] = versions.get(str(ver), 0) + 1
            if ver != 19:
                skipped_ver += 1
                tmp_path.unlink(missing_ok=True)
                print(f"  [{idx}/{len(new_ids)}] {rid}: skipped unsupported replay version={ver}", flush=True)
                continue

            # Quick parse check on round 0 (or full match) to confirm valid v19 decisions
            parser = MultiplayerLeagueParser(doc, target_username="5han", strict=False)
            samples = parser.parse_match()
            verified_rounds = sum(1 for r in parser.reports if r.get("verified"))
            if not samples:
                skipped_err += 1
                tmp_path.unlink(missing_ok=True)
                print(f"  [{idx}/{len(new_ids)}] {rid}: 0 verified decisions (reports={len(parser.reports)})", flush=True)
                continue

            if args.probe_only:
                tmp_path.unlink(missing_ok=True)
                print(f"  [PROBE {idx}/{len(new_ids)}] {rid}: version={ver}, verified_rounds={verified_rounds}/{len(parser.reports)}, decisions={len(samples)}", flush=True)
            else:
                final_path = out_dir / f"league_{rid}.ttrm"
                tmp_path.replace(final_path)
                added += 1
                print(f"  [{idx}/{len(new_ids)}] {rid}: SAVED ({verified_rounds}/{len(parser.reports)} rounds, {len(samples)} decisions)", flush=True)
        except Exception as exc:
            skipped_err += 1
            tmp_path.unlink(missing_ok=True)
            print(f"  [{idx}/{len(new_ids)}] {rid}: error {exc}", flush=True)

    total_final = len(list(out_dir.glob("league_*.ttrm")))
    print(f"[Expand] Done! versions={versions} | added={added}, skipped_ver={skipped_ver}, skipped_err={skipped_err} | total in {out_dir}={total_final}", flush=True)


if __name__ == "__main__":
    main()
