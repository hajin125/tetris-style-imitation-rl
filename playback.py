"""Stateful legal solo play, shared by the browser and offline evaluation."""
from collections import deque
from dataclasses import asdict
from engine import GameRules, PieceType, TetrisBoard, TETROMINO_BLOCKS
from engine.rng import BagGenerator
from inference import decision_sample, rank_actions, action_dict
from baselines import candidate_score
from rl_env.fast_board import SEASON2_LEAGUE_RULES


class SoloGame:
    def __init__(self, model=None, seed=42, max_pieces=200, rules=None,
                 board_factory=TetrisBoard, ranker=rank_actions):
        if type(seed) is not int or not 0 <= seed < 2**31 or type(max_pieces) is not int or max_pieces <= 0:
            raise ValueError('seed must be a nonnegative 31-bit integer and max_pieces positive')
        self.model, self.seed, self.max_pieces = model, seed, max_pieces
        self.ranker = ranker
        self.rules = rules or SEASON2_LEAGUE_RULES
        self.bag, self.board = BagGenerator(seed), board_factory()
        self.current, self.held = self.bag.next_piece(), PieceType.NONE
        self.combo, self.b2b = -1, 0
        self.history = deque(maxlen=16)
        self.board_history = deque(maxlen=8)
        self.lines = self.attack = self.count = self.holds = 0
        self.last_clear = False
        self.termination = None
        self.last_move = None
        self._ranked = None

    def choices(self):
        if self.termination:
            return []
        if self._ranked is None:
            sample = decision_sample({'board': self.board.grid, 'current_piece': int(self.current),
                'hold_piece': int(self.held), 'next_queue': [int(p) for p in self.bag.peek_next(5)],
                'combo': self.combo, 'b2b': self.b2b, 'history': list(self.history),
                'rules': asdict(self.rules), 'can_clutch': self.last_clear})
            if not sample.candidates:
                self.termination = 'blocked_spawn'
                self._ranked = []
            elif self.model is not None:
                if getattr(self.model, 'feature_variant', None) == 'observed_board_memory_v4':
                    self._ranked = self.ranker(self.model, sample, 3, completed_pieces=self.count,
                                              board_history=list(self.board_history))
                elif getattr(self.model, 'feature_variant', None) == 'observed_bag_v3':
                    self._ranked = self.ranker(self.model, sample, 3, completed_pieces=self.count)
                else:
                    self._ranked = self.ranker(self.model, sample, 3)
            else:
                self._ranked = [(candidate, None) for candidate in
                    sorted(sample.candidates, key=candidate_score, reverse=True)[:3]]
        return self._ranked

    def step(self):
        choices = self.choices()
        if not choices:
            return self.snapshot()
        chosen, probability = choices[0]
        before = [row[:] for row in self.board.grid]
        if chosen.hold_used:
            self.holds += 1
            old = self.current
            self.current = self.bag.next_piece() if self.held == PieceType.NONE else self.held
            self.held = old
        if self.current != chosen.piece:
            raise AssertionError('Hold/queue state diverged from selected candidate')
        result = self.board.lock_piece(self.current, chosen.x, chosen.y, chosen.rot,
            chosen.last_rotation, chosen.last_kick, self.b2b, self.combo, self.rules)
        if (result['lines_cleared'], result['tspin_type'], result['attack_sent'] + result['surge_attack']) != (
                chosen.lines_cleared, chosen.tspin_type, chosen.attack_sent):
            raise AssertionError('Candidate transition diverged from game')
        self.count += 1
        self.lines += chosen.lines_cleared
        self.attack += chosen.attack_sent
        self.b2b, self.combo = result['next_b2b'], result['next_combo']
        self.history.append((int(self.current), chosen.rot, chosen.phys_x, chosen.lines_cleared))
        self.board_history.append(before)
        self.last_clear = chosen.lines_cleared > 0
        self.last_move = action_dict(chosen, probability)
        self.last_move['cells'] = [[chosen.x + dx, chosen.y + dy]
                                   for dx, dy in TETROMINO_BLOCKS[chosen.piece][chosen.rot]]
        self.last_move['before_board'] = before
        if all(chosen.y + dy >= self.board.VISIBLE_HEIGHT for _, dy in TETROMINO_BLOCKS[self.current][chosen.rot]):
            if not (self.last_clear and self.rules.clutch):
                self.termination = 'lock_out'
        if self.count >= self.max_pieces and self.termination is None:
            self.termination = 'piece_limit'
        self.current = self.bag.next_piece()
        self._ranked = None
        return self.snapshot()

    def result(self):
        return {'seed': self.seed, 'pieces': self.count, 'piece_limit': self.max_pieces,
            'reached_limit': self.count == self.max_pieces, 'lines': self.lines, 'attack': self.attack,
            'termination': self.termination, 'attack_per_piece': self.attack / max(1, self.count),
            'holds': self.holds, 'height': max(self.board.get_column_heights()), 'holes': self.board.get_holes_count()}

    def snapshot(self):
        choices = self.choices()
        candidates = []
        for candidate, probability in choices:
            item = action_dict(candidate, probability)
            item['cells'] = [[candidate.x + dx, candidate.y + dy]
                             for dx, dy in TETROMINO_BLOCKS[candidate.piece][candidate.rot]]
            candidates.append(item)
        return {**self.result(), 'board': [row[:] for row in self.board.grid],
                'current_piece': int(self.current), 'hold_piece': int(self.held),
                'next_queue': [int(p) for p in self.bag.peek_next(5)], 'combo': self.combo, 'b2b': self.b2b,
                'last_move': self.last_move, 'candidates': candidates, 'game_over': self.termination is not None}
