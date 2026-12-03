"""Download newly available 5han (UID 5e9d4eec530bc13f9fdcd2c0 / torawo_is_asleep) replays
and build verified parallel caches in data/cache/ without altering the locked Val/Test split.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import shutil
import time
from pathlib import Path

from dataset import save_shard, source_fingerprint
from parser.fetcher import download_replay, fetch_league_replay_ids
from parser.tetrio_replay import MultiplayerLeagueParser


def _parse_and_cache_one(args):
    file_path_str, cache_dir_str, username, fp = args
    file_path = Path(file_path_str)
    cache_dir = Path(cache_dir_str)
    raw = file_path.read_bytes()
    chash = hashlib.sha256(raw).hexdigest()[:16]
    cache_path = cache_dir / f"{file_path.stem}-{username}-{chash}-{fp}.npz"
    if cache_path.exists():
        return file_path.name, -1, True, "cached"
    try:
        doc = json.loads(raw)
        rounds = doc.get("replay", {}).get("rounds", [])
        ver = rounds[0][0].get("replay", {}).get("options", {}).get("version") if (rounds and rounds[0]) else None
        if ver != 19:
            return file_path.name, 0, False, f"version={ver}"
        parser = MultiplayerLeagueParser(doc, target_username=username, strict=False)
        samples = parser.parse_match()
        if not samples:
            return file_path.name, 0, False, "0 verified decisions"
        group = str(doc.get("id", file_path.stem))
        save_shard(cache_path, samples, parser.reports, group)
        v_rounds = sum(1 for r in parser.reports if r.get("verified"))
        return file_path.name, len(samples), True, f"{v_rounds}/{len(parser.reports)} rounds"
    except Exception as exc:
        return file_path.name, 0, False, str(exc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", default="data/5han_augmented")
    p.add_argument("--out-dir", default="data/5han_expanded")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--limit", type=int, default=150)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    t0 = time.perf_counter()
    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy base 40 verified matches
    base_ids = set()
    for src in sorted(base_dir.glob("league_*.ttrm")):
        mid = src.stem.replace("league_", "")
        base_ids.add(mid)
        dst = out_dir / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)

    already = {f.stem.replace("league_", "") for f in out_dir.glob("league_*.ttrm")}
    recent_ids = fetch_league_replay_ids("5han", limit=args.limit, max_pages=6)
    new_ids = [rid for rid in recent_ids if rid not in already]
    print(f"[Expand] Base={len(base_ids)}, existing in {out_dir}={len(already)}, new to fetch={len(new_ids)}", flush=True)

    # 2. Download new replays sequentially (respectful to public API)
    downloaded = 0
    for i, rid in enumerate(new_ids, start=1):
        target = out_dir / f"league_{rid}.ttrm"
        if download_replay(rid, target):
            downloaded += 1
        if i % 10 == 0 or i == len(new_ids):
            print(f"  Downloaded {downloaded}/{i} of {len(new_ids)} new replays ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Parse & cache ALL matches in parallel across CPU workers; quarantine any invalid/non-v19 new file
    all_files = sorted(out_dir.glob("league_*.ttrm"))
    fp = source_fingerprint()
    print(f"[Expand] Parallel parsing & caching {len(all_files)} matches (workers={args.workers}, fp={fp})...", flush=True)
    tasks = [(str(f), str(cache_dir), "5han", fp) for f in all_files]
    ok_count = 0
    total_new_decisions = 0
    removed = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_parse_and_cache_one, t): t[0] for t in tasks}
        for idx, fut in enumerate(as_completed(futs), start=1):
            fname, n_dec, ok, msg = fut.result()
            if ok:
                ok_count += 1
                if n_dec > 0:
                    total_new_decisions += n_dec
            else:
                mid = fname.replace("league_", "").replace(".ttrm", "")
                if mid not in base_ids:
                    Path(futs[fut]).unlink(missing_ok=True)
                    removed.append((fname, msg))
            if idx % 15 == 0 or idx == len(all_files):
                print(f"  Parsed {idx}/{len(all_files)} | valid={ok_count} | removed_invalid={len(removed)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    final_files = sorted(out_dir.glob("league_*.ttrm"))
    print(
        f"[Expand] COMPLETE in {time.perf_counter()-t0:.1f}s | "
        f"Total verified matches in {out_dir}: {len(final_files)} (removed {len(removed)} invalid) | "
        f"Newly cached decisions: {total_new_decisions}",
        flush=True,
    )
    if removed:
        print("  Removed summary:", removed[:10], flush=True)


if __name__ == "__main__":
    main()
