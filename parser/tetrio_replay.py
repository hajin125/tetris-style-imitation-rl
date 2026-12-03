"""Validated .ttr/.ttrm replay reconstruction and decision-time samples."""
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Optional
from engine.pieces import PieceType
from engine.board import TetrisBoard
from engine.movegen import CandidateMove, generate_decision_candidates, match_candidate
from engine.rules import GameRules
from engine.rng import TetrIORNG, BagGenerator
from engine.simulator import ReplaySimulator, ReplayError


@dataclass
class PiecePlacementSample:
    board: TetrisBoard
    current_piece: PieceType
    hold_piece: PieceType
    next_queue: list
    placed_piece: PieceType
    rot: int
    x: int
    y: int
    hold_used: bool
    lines_cleared: int
    attack_sent: int
    combo: int
    b2b: int
    candidates: list
    target_candidate_idx: Optional[int]
    opp_board: TetrisBoard = field(default_factory=TetrisBoard)
    incoming_garbage: float = 0.
    garbage_timer: float = 0.
    history: list = field(default_factory=list)
    frame: float = 0.
    lock_frame: float = 0.
    match_id: str = ''
    round_id: int = 0
    opponent: str = ''
    tspin_type: Optional[str] = None
    rules: GameRules = field(default_factory=GameRules)
    verified: bool = False
    can_clutch: bool = False


class ReplayValidationError(ReplayError):
    pass


def _sample(record, match_id, round_id, opponent, opp_board, verified):
    candidates = generate_decision_candidates(record['board'], record['current_piece'],
        record['hold_piece'], record['next_queue'], record['b2b'], record['combo'],
        record['rules'], can_clutch=record['can_clutch'])
    idx = match_candidate(candidates, record['placed_piece'], record['rot'],
                          record['x'], record['y'], record['hold_used'], record['tspin_type'])
    return PiecePlacementSample(**{k: record[k] for k in (
        'board', 'current_piece', 'hold_piece', 'next_queue', 'placed_piece', 'rot', 'x', 'y',
        'hold_used', 'lines_cleared', 'attack_sent', 'combo', 'b2b', 'incoming_garbage',
        'garbage_timer', 'history', 'frame', 'lock_frame', 'tspin_type', 'rules', 'can_clutch')},
        candidates=candidates, target_candidate_idx=idx, opp_board=opp_board,
        match_id=match_id, round_id=round_id, opponent=opponent, verified=verified)


def _simulate(replay):
    simulator = ReplaySimulator(replay)
    error = None
    try:
        simulator.run()
    except (ValueError, OverflowError) as exc:
        error = f'frame {simulator.time}: {exc}'
    report = simulator.validation()
    if error:
        report['errors'].append(error)
        report['verified'] = False
    return simulator, report


class TetrioReplayParser:
    def __init__(self, replay_data, strict=True):
        self.replay_data = replay_data
        self.strict = strict
        if 'replay' not in replay_data or 'events' not in replay_data['replay']:
            raise ReplayError('Expected a solo .ttr replay with replay.events')
        self.round_data = replay_data['replay']
        self.options = self.round_data.get('options', {})
        self.report = {}

    def parse_placements(self):
        simulator, self.report = _simulate(self.round_data)
        if self.strict and not self.report['verified']:
            raise ReplayValidationError('; '.join(self.report['errors']) or 'Missing validation statistics')
        samples = [_sample(p, str(self.replay_data.get('id', 'solo')), 0, '',
                           TetrisBoard(), self.report['verified']) for p in simulator.placements]
        self.report['samples'] = len(samples)
        self.report['matched'] = sum(s.target_candidate_idx is not None for s in samples)
        if self.strict and self.report['matched'] != len(samples):
            raise ReplayValidationError(f"Unmatched decisions: {len(samples) - self.report['matched']}")
        return samples


KNOWN_PLAYER_UIDS = {
    '5han': '5e9d4eec530bc13f9fdcd2c0',
}


class MultiplayerLeagueParser:
    def __init__(self, match_data, target_username='5han', strict=True, target_uid=None):
        self.match_data = match_data
        self.target_username = target_username.lower()
        self.target_uid = target_uid if target_uid is not None else KNOWN_PLAYER_UIDS.get(self.target_username)
        self.strict = strict
        self.rounds = match_data.get('replay', {}).get('rounds', [])
        if not self.rounds:
            raise ReplayError('Expected a multiplayer .ttrm replay with replay.rounds')
        self.reports = []

    def _is_target(self, player):
        if player.get('username', '').lower() == self.target_username:
            return True
        if self.target_uid and player.get('id') == self.target_uid:
            return True
        return False

    def parse_match(self):
        samples = []
        self.reports = []
        for rid, players in enumerate(self.rounds):
            target = next((p for p in players if self._is_target(p)), None)
            if not target:
                continue
            opponent = next((p for p in players if p is not target), None)
            if not opponent:
                continue
            samples.extend(self._parse_single_round(target['replay'], opponent['replay'],
                rid, opponent.get('username', '')))
        return samples

    def _parse_single_round(self, target_rep, opp_rep, round_id=0, opponent=''):
        match_id = str(self.match_data.get('id', 'unknown'))
        try:
            target, tr = _simulate(target_rep)
            opp, opr = _simulate(opp_rep)
        except ReplayError as exc:
            self.reports.append({'match_id': match_id, 'round_id': round_id,
                                 'verified': False, 'errors': [str(exc)], 'samples': 0, 'matched': 0})
            if self.strict:
                raise ReplayValidationError(str(exc)) from exc
            return []
        verified = tr['verified'] and opr['verified']
        report = {'match_id': match_id, 'round_id': round_id, 'opponent': opponent,
                  'verified': verified, 'target': tr, 'opponent_validation': opr,
                  'errors': tr['errors'] + opr['errors'], 'samples': len(target.placements), 'matched': 0}
        self.reports.append(report)
        if not verified and self.strict:
            raise ReplayValidationError(f"{match_id} round {round_id}: " + '; '.join(report['errors']))
        # Invalid trajectories remain available to audit, but never enter training.
        if not verified:
            return []
        times = [t for t, _ in opp.snapshots]
        samples = []
        for record in target.placements:
            index = max(0, bisect_right(times, record['frame']) - 1)
            sample = _sample(record, match_id, round_id, opponent,
                             opp.snapshots[index][1].clone(), verified)
            samples.append(sample)
        report['matched'] = sum(s.target_candidate_idx is not None for s in samples)
        report['unmatched_frames'] = [s.lock_frame for s in samples if s.target_candidate_idx is None]
        if report['matched'] != len(samples):
            report['verified'] = False
            report['errors'].append(f"Unmatched candidate labels: {len(samples) - report['matched']}")
            if self.strict:
                raise ReplayValidationError(f"{match_id} round {round_id}: " + '; '.join(report['errors']))
            return []
        return samples
