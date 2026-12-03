"""Bounded offline solo rollouts; measures legal play, not multiplayer win rate."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import torch
from engine import TetrisBoard
from inference import model_from_checkpoint, rank_actions
from playback import SoloGame


def rollout(model=None, seed=42, max_pieces=100, rules=None):
    game = SoloGame(model, seed, max_pieces, rules, board_factory=TetrisBoard, ranker=rank_actions)
    while not game.termination:
        game.step()
    return game.result()


def benchmark(model=None, seeds=(42, 43, 44), max_pieces=100):
    results = [rollout(model, seed, max_pieces) for seed in seeds]
    return {'mode': 'offline_solo', 'policy': 'checkpoint' if model else 'heuristic',
            'games': results, 'mean_pieces': statistics.mean(r['pieces'] for r in results),
            'mean_lines': statistics.mean(r['lines'] for r in results),
            'mean_attack_per_piece': statistics.mean(r['attack_per_piece'] for r in results)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--max-pieces', type=int, default=100)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--output', default='reports/rollout.json')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint_bytes = Path(args.checkpoint).read_bytes() if args.checkpoint else None
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True) if checkpoint_bytes else None
    model = model_from_checkpoint(checkpoint, args.device) if checkpoint is not None else None
    result = benchmark(model, args.seeds, args.max_pieces)
    result['checkpoint'] = args.checkpoint
    result['checkpoint_sha256'] = hashlib.sha256(checkpoint_bytes).hexdigest() if checkpoint_bytes else None
    result['checkpoint_epoch'] = checkpoint.get('epoch') if checkpoint is not None else None
    result['evaluation_runtime'] = {'device': str(args.device), 'torch': str(torch.__version__),
        'cpu_threads': torch.get_num_threads(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}
    result['invocation'] = sys.argv[:]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
