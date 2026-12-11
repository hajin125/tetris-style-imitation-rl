"""Real-time local matches using the replay engine's input and combat rules."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict
import math
import threading
import time

from engine.pieces import PieceType, TETROMINO_BLOCKS, SPAWN_COORDS
from engine.srs_plus import get_kick_table
from engine.simulator import ReplaySimulator
from engine.rng import BagGenerator
from playback import select_battle_move
from rl_env.fast_board import FastBoard, SEASON2_LEAGUE_RULES
from rl_env.tetrio_1v1 import PlayerState


INPUTS = {'moveLeft', 'moveRight', 'softDrop', 'hardDrop', 'rotateCW', 'rotateCCW', 'rotate180', 'hold'}
AI_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix='arena-ai')


def input_rules():
    """Share the engine's shapes and kicks with the browser input predictor."""
    return {
        'blocks': [[TETROMINO_BLOCKS[PieceType(p)][r] for r in range(4)] for p in range(7)],
        'spawns': [SPAWN_COORDS[PieceType(p)] for p in range(7)],
        'kicks': [[[get_kick_table(PieceType(p), r, t) for t in range(4)]
                   for r in range(4)] for p in range(7)],
    }


def opening_preview(seed):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('seed must be a nonnegative 31-bit integer')
    return {'seed': seed, 'queue': [int(p) for p in BagGenerator(seed).peek_next(6)]}


def bounded_number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f'{name} must be a number')
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}')
    return float(value)


def validate_handling(values):
    if not isinstance(values, dict):
        raise ValueError('handling must be an object')
    return {
        'das_ms': bounded_number(values.get('das_ms', 100), 'DAS', 0, 500),
        'arr_ms': bounded_number(values.get('arr_ms', 16), 'ARR', 0, 100),
        'sdf': bounded_number(values.get('sdf', 20), 'Soft drop', 1, 41),
    }


class LivePlayer(ReplaySimulator):
    def __init__(self, seed, handling):
        options = {
            **asdict(SEASON2_LEAGUE_RULES), 'seed': seed, 'g': 0.02,
            'hasgarbage': True, 'b2bcharging': True,
            'handling': {'safelock': False},
        }
        super().__init__({'options': options}, capture=False)
        self.rules = SEASON2_LEAGUE_RULES
        # Retain enough locks for the 14-piece opener rule and recent telemetry.
        self.placements = deque(maxlen=32)
        self.pieces = 0
        self.last_event = None
        self.recent_events = deque(maxlen=4)
        self.set_handling(handling)
        self.event({'type': 'start'})

    def set_handling(self, values):
        self.handling.update(das=values['das_ms'] * 0.06,
                             arr=values['arr_ms'] * 0.06, sdf=values['sdf'])

    def release_keys(self):
        for key in list(self.keys):
            self.event({'type': 'keyup', 'data': {'key': key}})
        self.keys.clear()
        for shift in self.shifts.values():
            shift.update(held=False, das=0., arr=0.)

    def lock(self):
        if self.topped_out or self.active_piece == PieceType.NONE:
            return
        sent_before = self.total_sent
        cells = [[self.active_x + x, self.y_int + y]
                 for x, y in TETROMINO_BLOCKS[self.active_piece][self.active_rot]]
        occupied = {tuple(cell) for cell in cells}
        clear_rows = [y for y, row in enumerate(self.board.grid)
                      if all(value or (x, y) in occupied for x, value in enumerate(row))]
        is_pc = bool(clear_rows) and not any(
            value or (x, y) in occupied for y, row in enumerate(self.board.grid)
            if y not in clear_rows for x, value in enumerate(row))
        super().lock()
        self.pieces += 1
        placement = self.placements[-1]
        self.last_event = {
            'id': self.pieces, 'lines': placement['lines_cleared'],
            'spin': placement['tspin_type'], 'piece': int(placement['placed_piece']),
            'attack': placement['attack_sent'], 'sent': self.total_sent - sent_before,
            'cells': cells, 'clear_rows': clear_rows, 'is_pc': is_pc,
            'combo': self.current_combo, 'b2b': self.current_b2b,
        }
        self.recent_events.append(self.last_event)

    def as_policy_player(self, seconds):
        player = PlayerState(1, 1, self.rules)
        player.board = FastBoard.from_grid(self.board.grid)
        player.bag = copy.deepcopy(self.bag)
        player.current, player.held = int(self.active_piece), int(self.hold_piece)
        player.b2b, player.combo = self.current_b2b, self.current_combo
        player.history = deque(self.history, maxlen=4)
        player.pending = [{'amt': g['amt'], 'ready_frame': g['ready']} for g in self.pending]
        player.last_clear = self.last_was_clear
        player.total_sent = self.total_sent
        player.telemetry.pieces = self.pieces
        player.next_time = seconds
        return player

    def snapshot(self, seconds):
        active = ghost = []
        if self.active_piece != PieceType.NONE and not self.topped_out:
            blocks = TETROMINO_BLOCKS[self.active_piece][self.active_rot]
            active = [[self.active_x + x, self.y_int + y] for x, y in blocks]
            ghost_y = self.y_int
            while self.valid(y=ghost_y - 1):
                ghost_y -= 1
            ghost = [[self.active_x + x, ghost_y + y] for x, y in blocks]
        return {
            'board': [row[:] for row in self.board.grid], 'piece': int(self.active_piece),
            'active': active, 'ghost': ghost, 'hold': int(self.hold_piece),
            'can_hold': self.can_hold, 'next': [int(p) for p in self.bag.peek_next(5)],
            'pieces': self.pieces, 'lines': self.total_lines,
            'b2b': self.current_b2b, 'combo': self.current_combo,
            'pending': sum(g['amt'] for g in self.pending),
            'sent': self.total_sent, 'attack': self.total_attack,
            'pps': self.pieces / max(seconds, 1),
            'apm': self.total_attack * 60 / max(seconds, 1),
            'topped_out': self.topped_out, 'event': self.last_event,
            'events': list(self.recent_events),
            'motion': {
                'x': self.active_x, 'y': self.active_y, 'rot': self.active_rot,
                'gravity': self.gravity, 'locking': self.locking,
                'lockresets': self.lockresets, 'rotresets': self.rotresets,
                'total_rotations': self.total_rotations, 'lowest_y': self.lowest_y,
                'keys': list(self.keys), 'shifts': copy.deepcopy(self.shifts),
                'last_shift': self.last_shift, 'last_clear': self.last_was_clear,
                'queue': [int(p) for p in self.bag.peek_next(14)],
            },
        }


def choose_move(model, actor, other, rules):
    if not actor.refresh_candidates(rules):
        return None
    index, _ = select_battle_move(model, actor, other, rules)
    return actor.candidates[index]


class HumanMatch:
    def __init__(self, model, label, *, seed=42, ai_pps=2.0, handling=None,
                 clock=time.monotonic, executor=AI_WORKERS):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError('seed must be a nonnegative 31-bit integer')
        self.ai_pps = bounded_number(ai_pps, 'AI PPS', 0.25, 10)
        self.handling = validate_handling({} if handling is None else handling)
        self.players = [LivePlayer(seed, self.handling), LivePlayer(seed, self.handling)]
        self.model, self.label = model, label
        self.clock, self.executor = clock, executor
        self.lock = threading.RLock()
        self.last_wall_time = clock()
        self.seconds = 0.0
        self.frame_remainder = 0.0
        self.paused = True
        self.has_started = False
        self.game_over = False
        self.winner = None
        self.error = None
        self.pause_reason = ''
        self.last_seq = -1
        self.next_ai_time = 1 / self.ai_pps
        self.future = None
        self.closed = False
        self.stream_owner = None

    def close(self):
        with self.lock:
            self.closed = True
            self.paused = True
            self.players[0].release_keys()
            if self.future:
                self.future.cancel()

    def _schedule_ai(self):
        if self.future is None and not self.game_over and not self.closed:
            actor = self.players[1].as_policy_player(self.seconds)
            other = self.players[0].as_policy_player(self.seconds)
            self.future = self.executor.submit(choose_move, self.model, actor, other, actor.rules)

    def _transfer_attacks(self, side):
        actor, other = self.players[side], self.players[1 - side]
        for packet in actor.outgoing:
            other.pending.append({
                'amt': packet['amt'], 'ready': actor.time + actor.rules.garbagespeed
                + actor.rules.garbageare,
            })
            other.total_received += packet['amt']
        actor.outgoing.clear()

    def _finish_if_needed(self):
        human, ai = self.players
        if human.topped_out or ai.topped_out:
            self.game_over = True
            self.winner = None if human.topped_out == ai.topped_out else ('ai' if human.topped_out else 'human')
        if self.game_over:
            human.release_keys()

    def _apply_ai(self):
        try:
            candidate = self.future.result()
        except Exception as exc:
            self.error = f'AI 계산 실패 · {exc}'
            self.paused = True
            self.players[0].release_keys()
            self.future = None
            return
        self.future = None
        ai = self.players[1]
        ai.time = self.seconds * 60
        if candidate is None:
            ai.topped_out = True
        else:
            if candidate.hold_used:
                ai.hold()
            ai.active_x, ai.active_y = candidate.x, float(candidate.y)
            ai.active_rot = candidate.rot
            ai.last_rotation, ai.last_kick = candidate.last_rotation, candidate.last_kick
            ai.spin_type = candidate.tspin_type
            if int(ai.active_piece) != int(candidate.piece) or not ai.valid():
                self.error = 'AI 착수 상태가 맞지 않습니다. 새 경기를 시작해 주세요.'
                self.paused = True
                self.players[0].release_keys()
                return
            ai.lock()
            self._transfer_attacks(1)
        # A slow inference never produces a burst of catch-up placements.
        if self.seconds - self.next_ai_time <= 1 / 60 + 1e-8:
            self.next_ai_time += 1 / self.ai_pps
        else:
            self.next_ai_time = self.seconds + 1 / self.ai_pps
        self._finish_if_needed()
        if not self.game_over:
            self._schedule_ai()

    def _advance(self, elapsed):
        # Fixed ticks keep handling and gravity independent of HTTP polling rate.
        available = self.frame_remainder + elapsed
        frames = math.floor(available * 60 + 1e-8)
        self.frame_remainder = max(0., available - frames / 60)
        for _ in range(frames):
            if self.game_over or self.paused:
                break
            self.seconds += 1 / 60
            self.players[0].advance(self.seconds * 60)
            self.players[1].time = self.seconds * 60
            self._transfer_attacks(0)
            self._finish_if_needed()
            self._play_ready_ai()
        self._finish_if_needed()
        self._play_ready_ai()

    def _play_ready_ai(self):
        if not self.game_over and not self.paused and self.seconds + 1e-8 >= self.next_ai_time and self.future and self.future.done():
            self._apply_ai()

    def update(self, body):
        seq = body.get('seq')
        if type(seq) is not int or seq < 0:
            raise ValueError('seq must be a nonnegative integer')
        events = body.get('events', [])
        if not isinstance(events, list) or len(events) > 64:
            raise ValueError('events must contain at most 64 inputs')
        for event in events:
            if (not isinstance(event, dict) or event.get('key') not in INPUTS
                    or event.get('type') not in ('keydown', 'keyup')):
                raise ValueError('Unknown input')
        if 'paused' in body and type(body['paused']) is not bool:
            raise ValueError('paused must be a boolean')
        handling = validate_handling(body['handling']) if 'handling' in body else None
        pps = bounded_number(body['ai_pps'], 'AI PPS', 0.25, 10) if 'ai_pps' in body else None
        with self.lock:
            if self.closed:
                raise KeyError('경기가 종료되었습니다. 새 경기를 시작해 주세요.')
            if seq <= self.last_seq:
                return self.snapshot()
            self.last_seq = seq
            self._advance_clock()
            if handling:
                self.handling = handling
                self.players[0].release_keys()
                self.players[0].set_handling(handling)
            if pps is not None and pps != self.ai_pps:
                self.ai_pps = pps
                self.next_ai_time = self.seconds + 1 / pps
            if 'paused' in body and not self.game_over:
                self.paused = body['paused'] or bool(self.error)
                self.has_started |= not self.paused
                self.players[0].release_keys()
                self.pause_reason = ''
            if not self.paused and not self.game_over:
                human = self.players[0]
                for event in events:
                    if event['type'] == 'keydown' and event['key'] in human.keys:
                        continue
                    human.event({'type': event['type'], 'data': {'key': event['key']}})
                    self._transfer_attacks(0)
                    self._finish_if_needed()
                    if self.game_over:
                        break
                self._schedule_ai()
            return self.snapshot()

    def _advance_clock(self):
        now = self.clock()
        elapsed = max(0, now - self.last_wall_time)
        self.last_wall_time = now
        if elapsed > 1 and not self.paused and not self.game_over:
            self.paused = True
            self.pause_reason = '연결이 잠시 끊겨 일시정지했습니다.'
            self.players[0].release_keys()
        if not self.paused and not self.game_over:
            self._advance(elapsed)

    def tick(self):
        """Advance independently of incoming inputs; leave their sequence intact."""
        with self.lock:
            if self.closed:
                raise KeyError('경기가 종료되었습니다.')
            self._advance_clock()
            return self.snapshot()

    def disconnect(self, owner):
        with self.lock:
            if self.stream_owner is owner:
                self.stream_owner = None
                self.paused = True
                self.players[0].release_keys()
                self.last_wall_time = self.clock()

    def snapshot(self):
        return {
            'ack': self.last_seq,
            'has_started': self.has_started,
            'seconds': self.seconds, 'paused': self.paused, 'game_over': self.game_over,
            'winner': self.winner, 'ai_pps': self.ai_pps, 'handling': dict(self.handling),
            'players': [p.snapshot(self.seconds) for p in self.players],
            'error': self.error, 'pause_reason': self.pause_reason,
            'ai_waiting': bool(self.future and not self.future.done() and self.seconds >= self.next_ai_time),
        }
