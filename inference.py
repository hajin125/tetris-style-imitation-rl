"""Offline candidate ranking using the same feature schema as training."""
import argparse
import json
from pathlib import Path
from numbers import Integral
import math
import torch
from dataset import FEATURE_SCHEMA, collate_tetris_batch
from engine import GameRules, PieceType, TetrisBoard, generate_decision_candidates
from parser.tetrio_replay import PiecePlacementSample
from models.registry import model_class, validated_model_args


def load_model(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return model_from_checkpoint(checkpoint, device)


def model_from_checkpoint(checkpoint, device='cpu'):
    if not isinstance(checkpoint, dict) or checkpoint.get('feature_schema') not in (FEATURE_SCHEMA, 4):
        raise ValueError('Checkpoint must use a supported feature schema (3 or 4); old raw weights require retraining')
    kind = checkpoint.get('model_type')
    model = model_class(kind)(**validated_model_args(kind, checkpoint.get('model_args', {}))).to(device)
    expected_variant = getattr(model, 'feature_variant', None)
    if checkpoint.get('config', {}).get('feature_variant') != expected_variant:
        raise ValueError('Checkpoint observed feature variant differs from its architecture')
    model.load_state_dict(checkpoint['model_state'])
    model.checkpoint_meta = {key: checkpoint.get(key) for key in ('epoch', 'best_top1', 'model_type', 'feature_schema')}
    model.eval()
    return model


def piece(value):
    return PieceType[value.upper()] if isinstance(value, str) else PieceType(value)


def decision_sample(state):
    board = TetrisBoard(state.get('board'))
    opponent = TetrisBoard(state.get('opp_board'))
    if any(not isinstance(cell, Integral) or not 0 <= cell <= 8
           for field in (board, opponent) for row in field.grid for cell in row):
        raise ValueError('Board cells must be integer IDs in 0..8')
    current = piece(state.get('current_piece', 'T'))
    held = piece(state.get('hold_piece', 'NONE'))
    queue = [piece(p) for p in state.get('next_queue', ['I', 'O', 'S', 'Z', 'J'])]
    if current == PieceType.NONE or len(queue) != 5 or PieceType.NONE in queue:
        raise ValueError('State needs a current piece and exactly five next pieces')
    history = [list(item) for item in state.get('history', [])]
    if any(len(item) != 4 or any(not isinstance(value, Integral) for value in item) or
            not (0 <= item[0] <= 6 and 0 <= item[1] <= 3 and 0 <= item[2] <= 9 and 0 <= item[3] <= 4) for item in history):
        raise ValueError('History entries must be [piece_id, rotation, physical_x, cleared_lines]')
    rules = GameRules(**state.get('rules', {}))
    combo, b2b = int(state.get('combo', -1)), int(state.get('b2b', 0))
    if combo < -1 or b2b < 0:
        raise ValueError('combo must be at least -1 and b2b nonnegative')
    if any(not math.isfinite(float(state.get(key, 0))) or float(state.get(key, 0)) < 0
           for key in ('incoming_garbage', 'garbage_timer')):
        raise ValueError('Garbage amount and timer must be finite and nonnegative')
    can_clutch = bool(state.get('can_clutch', False))
    candidates = generate_decision_candidates(board, current, held, queue, b2b, combo,
        rules, can_hold=state.get('can_hold', True), can_clutch=can_clutch)
    return PiecePlacementSample(board=board, current_piece=current, hold_piece=held,
        next_queue=queue, placed_piece=current, rot=0, x=0, y=0, hold_used=False,
        lines_cleared=0, attack_sent=0, combo=combo, b2b=b2b, candidates=candidates,
        target_candidate_idx=None, opp_board=opponent, history=history,
        incoming_garbage=float(state.get('incoming_garbage', 0)),
        garbage_timer=float(state.get('garbage_timer', 0)), rules=rules, can_clutch=can_clutch)


def rank_actions(model, sample, top_k=3, opponent_context=None, completed_pieces=None, board_history=None):
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    device = next(model.parameters()).device
    if getattr(model, 'feature_schema', 3) == 4:
        import numpy as np
        from dataset import encode_sample
        from rl_env.fast_board import FastBoard
        from v4_features import collate_v4_batch, compute_cand_v4_features, compute_remaining_bag_mask, compute_v4_context
        base_enc = encode_sample(sample)
        own_g = np.asarray(sample.board.grid, dtype=np.uint8)
        opp_g = np.asarray(sample.opp_board.grid, dtype=np.uint8)
        fb = FastBoard.from_grid(sample.board.grid)
        ofb = FastBoard.from_grid(sample.opp_board.grid)
        piece_idx = int(completed_pieces or 0)
        base_enc['board_garbage'] = (own_g == 8)[None]
        base_enc['opp_board_garbage'] = (opp_g == 8)[None]
        base_enc['v4_context'] = compute_v4_context(
            piece_count=piece_idx, rem_bag_7bit=compute_remaining_bag_mask([]),
            b2b=int(sample.b2b), incoming_garbage=float(sample.incoming_garbage),
            garbage_timer_frames=float(sample.garbage_timer),
            opp_max_h=float(ofb.max_height()), opp_garbage_h=float(ofb.garbage_row_count()),
            opp_b2b=0, opp_pending=0.0, rules=sample.rules,
        )
        base_enc['cand_v4_features'] = compute_cand_v4_features(
            candidates=sample.candidates, current_b2b=int(sample.b2b),
            before_max_h=float(fb.max_height()), before_holes=float(fb.holes_count()),
            incoming_garbage=float(sample.incoming_garbage),
            ready_incoming=(float(sample.incoming_garbage) if sample.garbage_timer <= 1.0 else 0.0),
            piece_idx=piece_idx, total_sent_so_far=0, rules=sample.rules,
        )
        raw = collate_v4_batch([base_enc])
    elif getattr(model, 'feature_variant', None):
        from dataset import encode_sample
        from feature_dispatch import encode_policy_observations
        encoded = {**encode_sample(sample), **encode_policy_observations(model, sample, opponent_context, completed_pieces, board_history)}
        raw = collate_tetris_batch([encoded])
    else:
        raw = collate_tetris_batch([sample])
    batch = {k: v.to(device) for k, v in raw.items()}
    with torch.inference_mode():
        probabilities = model(**batch)['probs'][0].cpu()
    values, indices = probabilities.topk(min(top_k, len(sample.candidates)))
    return [(sample.candidates[i], float(value)) for value, i in zip(values, indices)]


def action_dict(candidate, probability):
    return {'piece': candidate.piece.name, 'hold_used': candidate.hold_used,
            'x': candidate.x, 'physical_x': candidate.phys_x, 'y': candidate.y,
            'rotation': candidate.rot, 'spin': candidate.tspin_type,
            'lines': candidate.lines_cleared, 'attack': candidate.attack_sent,
            'probability': probability, 'path': list(candidate.path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', help='runs/v2/best.pt or another schema-compatible checkpoint')
    p.add_argument('--state', help='JSON state; board rows run from bottom to top')
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    state = json.loads(Path(args.state).read_text(encoding='utf-8')) if args.state else {}
    model = load_model(args.checkpoint, args.device)
    sample = decision_sample(state)
    context = {'placements': state.get('opponent_placements', []), 'frame': state.get('decision_frame', 0.)}
    print(json.dumps([action_dict(c, probability) for c, probability in
        rank_actions(model, sample, args.top_k, context, state.get('completed_pieces'), state.get('previous_boards'))], indent=2))


if __name__ == '__main__':
    main()
