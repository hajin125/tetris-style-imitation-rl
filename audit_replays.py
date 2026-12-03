"""Audit every player trajectory against recorded statistics and full snapshots."""
import argparse
import glob
import json
from pathlib import Path
from engine.simulator import ReplaySimulator, ReplayError


def audit(paths):
    reports = []
    for path in paths:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        replay = data.get('replay', {})
        rounds = replay.get('rounds', [[{'username': 'solo', 'replay': replay}]])
        for rid, players in enumerate(rounds):
            for player in players:
                try:
                    sim = ReplaySimulator(player['replay'])
                    try:
                        sim.run()
                        report = sim.validation()
                    except (ValueError, OverflowError) as exc:
                        report = sim.validation()
                        report['verified'] = False
                        report['errors'].append(f'frame {sim.time}: {exc}')
                except ReplayError as exc:
                    report = {'verified': False, 'errors': [str(exc)], 'actual': {}, 'expected': {}}
                report.update(file=str(path), match_id=str(data.get('id', path)),
                              round_id=rid, player=player.get('username', ''))
                reports.append(report)
        current = [r for r in reports if r['file'] == str(path)]
        print(f'{Path(path).name}: {sum(r["verified"] for r in current)}/{len(current)} trajectories verified', flush=True)
    return {'files': len(paths), 'trajectories': len(reports),
            'verified': sum(r['verified'] for r in reports), 'reports': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', default=['data/5han_league/*.ttrm', 'test_5han_40l.ttr'])
    parser.add_argument('--output', default='reports/replay_audit.json')
    parser.add_argument('--allow-unverified', action='store_true', help='Return zero even if audit finds failures')
    args = parser.parse_args()
    paths = sorted({p for pattern in args.paths for p in glob.glob(pattern)})
    if not paths: parser.error('No replay files matched')
    result = audit(paths)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{result["verified"]}/{result["trajectories"]} verified; report: {output}')
    return 0 if args.allow_unverified or result['verified'] == result['trajectories'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
