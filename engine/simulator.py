"""Offline v19 replay simulation with fractional frames and deterministic inputs.

Public replay events are the only inputs. No game connection or account is used.
Unsupported options are rejected; validation is separate from reconstruction.
"""
import math
from collections import deque
from dataclasses import replace
from .board import TetrisBoard
from .pieces import PieceType, CHAR_TO_PIECE, SPAWN_COORDS, TETROMINO_BLOCKS
from .srs_plus import is_valid_position, try_rotation, spawn_position
from .rules import GameRules
from .rng import BagGenerator, TetrIORNG


class ReplayError(ValueError):
    pass


def resolve_options(replay):
    # End exports contain the complete option set; initial overrides take priority.
    options = {}
    end_frame = 0
    for event in reversed(replay.get('events', [])):
        if event['type'] == 'end':
            options.update(event.get('data', {}).get('options') or {})
            end_frame = event.get('frame', 0)
            break
    # These options are mutated during play. An end export contains their
    # final values, not the values at the start of a long match.
    for value, rate, margin in (
            ('garbagemultiplier', 'garbageincrease', 'garbagemargin'),
            ('garbagecap', 'garbagecapincrease', 'garbagecapmargin')):
        if value in options and value not in replay.get('options', {}) and options.get(rate, 0):
            increase = max(0, end_frame - options.get(margin, 0)) * options[rate] / 60
            options[value] = round(options[value] - increase, 10)
    options.update(replay.get('options', {}))
    return options


def decode_board(rows):
    if len(rows) != 40 or any(len(row) != 10 for row in rows):
        raise ReplayError('Only 10x40 replay boards are supported')
    def cell(value):
        if value is None or value == 0:
            return 0
        if isinstance(value, int):
            return value
        if value in ('gb', 'gbd'):
            return 8
        if str(value).upper() in CHAR_TO_PIECE:
            return int(CHAR_TO_PIECE[str(value).upper()]) + 1
        raise ReplayError(f'Unsupported board cell: {value!r}')
    return TetrisBoard([[cell(c) for c in row] for row in reversed(rows)])


class ReplaySimulator:
    def __init__(self, replay, capture=True):
        self.replay = replay
        self.options = resolve_options(replay)
        op = self.options
        if op.get('version', 19) != 19:
            raise ReplayError('Only replay engine version 19 is supported')
        for key, accepted in {'bagtype': {'7-bag'}, 'kickset': {'SRS+'},
                'roundmode': {'down'}, 'garbageentry': {'instant'},
                'passthrough': {'zero', 'consistent', 'full'}}.items():
            if key in op and op[key] not in accepted:
                raise ReplayError(f'Unsupported {key}: {op[key]}')
        if op.get('boardwidth', 10) != 10 or op.get('boardheight', 20) != 20 or op.get('boardbuffer', 20) != 20:
            raise ReplayError('Only 10x20 + 20 buffer boards are supported')
        for flag in ('zenith', 'levels', 'inverted', 'usebombs'):
            if op.get(flag):
                raise ReplayError(f'Unsupported replay option: {flag}')
        if op.get('map') or op.get('garbagequeue') or op.get('garbagephase', 0) or op.get('garbagefavor', 0):
            raise ReplayError('Custom maps, queued garbage, and garbage favor are unsupported')
        for key in ('infinite_hold', 'infinite_movement', 'garbageattackcap',
                    'garbageabsolutecap', 'messiness_timeout', 'b2bextras'):
            if op.get(key):
                raise ReplayError(f'Unsupported replay option: {key}')
        for key, expected in {'allclears': True, 'allow_harddrop': True,
                'receivemultiplier': 1, 'garbageholesize': 1, 'garbagetargetbonus': 'none'}.items():
            if key in op and op[key] != expected:
                raise ReplayError(f'Unsupported {key}: {op[key]}')
        if op.get('b2bcharging') and op.get('b2bchaining'):
            raise ReplayError('Simultaneous B2B charging and chaining is unsupported')
        self.rules = GameRules.from_options(op)
        self.gravity = op.get('g', .02)
        self.garbage_multiplier = self.rules.garbagemultiplier
        self.garbage_cap = self.rules.garbagecap
        self.handling = {'das': 10., 'arr': 2., 'dcd': 0., 'sdf': 6,
                         'cancel': False, 'safelock': True, 'irs': 'off', 'ihs': 'off', 'may20g': True}
        self.handling.update(op.get('handling', {}))
        self.bag = BagGenerator(op.get('seed', 0), op.get('no_szo', False))
        self.rngex = TetrIORNG(op.get('seed', 0))
        self.board = TetrisBoard()
        self.initial_bag = list(self.bag.queue)
        self.hold_piece = PieceType.NONE
        self.current_b2b, self.current_combo = 0, -1
        self.time = 0.
        self.started = False
        self.ended = False
        self.topped_out = False
        self.last_was_clear = False
        self.wait_until = 0.
        self.buffered_rot = 0
        self.buffered_hold = False
        self.keys = set()
        self.shifts = {-1: {'held': False, 'das': 0., 'arr': 0.},
                        1: {'held': False, 'das': 0., 'arr': 0.}}
        self.last_shift = -1
        self.wall_hit = False
        self.pending = []
        self.outgoing = []
        self.interaction_id = 0
        self.seen_iges = set()
        self.last_column = None
        self.column_changed = False
        self.total_lines = self.total_attack = self.total_sent = self.total_received = self.total_garbage_cleared = 0
        self.history = deque(maxlen=4)
        self.placements = []
        self.snapshots = [(0., self.board.clone())]
        self.checkpoint_errors = []
        self.capture = capture
        self.active_piece = PieceType.NONE
        self.safelock = 0
        self.spins = {'mini': 0, 'full': 0}

    @property
    def y_int(self):
        return math.floor(self.active_y + 1e-8)

    def valid(self, x=None, y=None, rot=None):
        return is_valid_position(self.active_piece, self.active_rot if rot is None else rot,
            self.active_x if x is None else x, self.y_int if y is None else math.floor(y + 1e-8), self.board.grid)

    def spawn(self, piece=None, is_hold=False):
        if self.wall_hit and self.handling['dcd']:
            for st in self.shifts.values():
                st['das'] = min(st['das'], self.handling['das'] - self.handling['dcd'])
                st['arr'] = self.handling['arr']
        self.active_piece = self.bag.next_piece() if piece is None else piece
        self.active_x, sy = SPAWN_COORDS[self.active_piece]
        self.active_y = sy + .04
        self.active_rot = 0
        self.last_rotation = False
        self.last_kick = 0
        self.spin_type = None
        self.locking = self.lockresets = self.rotresets = 0
        self.total_rotations = 0
        self.lowest_y = self.y_int
        self.wall_hit = False
        if not is_hold:
            self.can_hold = True
            self.hold_used = False
            self.turn = {'board': self.board.clone(), 'current_piece': self.active_piece,
                'hold_piece': self.hold_piece, 'next_queue': self.bag.peek_next(5),
                'combo': self.current_combo, 'b2b': self.current_b2b,
                'history': list(self.history), 'frame': getattr(self, '_step_end', self.time),
                'incoming_garbage': sum(g['amt'] for g in self.pending),
                'garbage_timer': min((max(0., g['ready'] - self.time) if math.isfinite(g['ready']) else self.rules.garbagespeed
                                      for g in self.pending), default=0.),
                'can_clutch': self.last_was_clear, 'rules': self.effective_rules()}
        spawn = spawn_position(self.active_piece, self.board.grid,
            can_clutch=self.last_was_clear and self.rules.clutch)
        if spawn is None:
            self.topped_out = True
            return
        self.active_x, sy = spawn
        self.active_y = sy + .04
        if not is_hold:
            if self.buffered_hold or (self.handling['ihs'] == 'hold' and 'hold' in self.keys):
                self.buffered_hold = False
                self.hold()
            rotation = self.buffered_rot
            if self.handling['irs'] == 'hold':
                rotation = int('rotateCW' in self.keys) - int('rotateCCW' in self.keys) + 2 * int('rotate180' in self.keys)
            self.buffered_rot = 0
            if rotation % 4:
                self.rotate(rotation % 4)
        if not self.topped_out and self.is_20g():
            self.slam()

    def is_20g(self):
        g = self.gravity
        if 'softDrop' in self.keys:
            return (self.handling['sdf'] == 41 or g * self.handling['sdf'] >= 20) and self.handling['may20g']
        return g >= 20 and self.options.get('gravitymay20g', True)

    def slam(self):
        while self.valid(y=self.active_y - 1):
            self.active_y -= 1
            if self.y_int < self.lowest_y:
                self.lowest_y = self.y_int
                self.lockresets = self.rotresets = 0

    def effective_rules(self):
        return replace(self.rules, garbagemultiplier=self.garbage_multiplier)

    def shift(self, direction):
        if self.sleeping or self.topped_out:
            return False
        if self.valid(x=self.active_x + direction):
            self.active_x += direction
            self.last_rotation = False
            self.last_kick = 0
            self.spin_type = None
            self.wall_hit = False
            self.reset_lock()
            if self.is_20g():
                self.slam()
            return True
        self.wall_hit = True
        return False

    def reset_lock(self, rotation=False):
        self.lockresets = min(31, self.lockresets + 1)
        if rotation:
            self.rotresets = min(63, self.rotresets + 1)
        if self.lockresets < self.options.get('lockresets', 15):
            self.locking = 0.

    @property
    def sleeping(self):
        return self.time < self.wait_until - 1e-8

    def rotate(self, diff):
        if self.sleeping:
            if self.handling['irs'] == 'tap':
                self.buffered_rot = (self.buffered_rot + diff) % 4
            return
        if diff == 2 and not self.rules.allow180:
            return
        target = (self.active_rot + diff) % 4
        res = try_rotation(self.active_piece, self.active_rot, target,
                           self.active_x, self.y_int, self.board.grid)
        if res:
            self.active_x, ny, kick = res
            if kick:
                self.active_y = (self.active_y + ny - self.y_int) if self.total_rotations > self.options.get('lockresets', 15) + 15 else ny + .9
            self.active_rot = target
            self.last_rotation = True
            self.last_kick = 4 if kick == 4 else 0
            self.spin_type = self.board.check_spin(self.active_piece, self.active_x,
                self.y_int, target, True, self.last_kick, self.rules)
            self.reset_lock(True)
            self.total_rotations += 1
            if self.wall_hit and self.handling['dcd']:
                for st in self.shifts.values():
                    st['das'] = min(st['das'], self.handling['das'] - self.handling['dcd'])
                    st['arr'] = self.handling['arr']

    def hold(self):
        if self.sleeping:
            if self.handling['ihs'] == 'tap':
                self.buffered_hold = True
            return
        if not self.can_hold:
            return
        old = self.active_piece
        held = self.hold_piece
        self.hold_piece = old
        self.can_hold = False
        self.hold_used = True
        self.spawn(None if held == PieceType.NONE else held, is_hold=True)

    def step(self, dt):
        if dt <= 0 or not self.started or self.ended or self.topped_out:
            return
        self.safelock = max(0, self.safelock - 1)
        st = self.shifts[self.last_shift]
        if st['held']:
            active_dt = max(0., dt - max(0., self.handling['das'] - st['das']))
            st['das'] = min(self.handling['das'], st['das'] + dt)
            if st['das'] >= self.handling['das'] and not self.sleeping:
                st['arr'] += active_dt
                arr = self.handling['arr']
                count = 10 if arr == 0 else math.floor(st['arr'] / arr)
                st['arr'] -= arr * count
                for _ in range(count):
                    self.shift(self.last_shift)
        if self.sleeping:
            return
        g = self.gravity
        distance = g * dt
        if 'softDrop' in self.keys:
            distance = 400 * dt if self.handling['sdf'] == 41 else max(distance * self.handling['sdf'], .05 * self.handling['sdf'])
        if self.lockresets >= self.options.get('lockresets', 15) and not self.valid(y=self.active_y - 1):
            distance = 20
        if self.rotresets > self.options.get('lockresets', 15) + 15:
            distance += .5 * dt * (self.rotresets - self.options.get('lockresets', 15) - 15)
        while distance > 1e-9:
            amount = min(1., distance)
            new_y = round(self.active_y - amount, 6)
            if abs(new_y - round(new_y)) < 1e-9:
                new_y -= .000001
            if not self.valid(y=new_y) or not self.valid(y=self.active_y - 1):
                self.locking += dt
                if self.locking > self.options.get('locktime', 30) or self.lockresets >= self.options.get('lockresets', 15):
                    self.safelock = 7 if self.handling['safelock'] else 0
                    self.lock()
                break
            old_int = self.y_int
            self.active_y = new_y
            if self.y_int != old_int:
                self.last_rotation = False
                self.last_kick = 0
                self.spin_type = None
            if self.y_int < self.lowest_y:
                self.lowest_y = self.y_int
                self.lockresets = self.rotresets = 0
            distance -= amount

    def advance(self, time):
        if time < self.time - 1e-7:
            raise ReplayError(f'Events run backwards: {time} < {self.time}')
        while self.time < time - 1e-8:
            boundary = min(time, math.floor(self.time + 1e-8) + 1.)
            if self.sleeping:
                boundary = min(boundary, self.wait_until)
            # Inputs store a fractional offset within a frame. Subtract those
            # offsets locally, as the client does, rather than large absolute
            # timestamps (which lose precision in long matches).
            frame = math.floor(self.time + 1e-8)
            dt = round(boundary - frame, 6) - round(self.time - frame, 6)
            self._step_end = boundary
            self.step(dt)
            del self._step_end
            self.time = boundary
            if self.started and not self.topped_out and not self.ended and self.active_piece == PieceType.NONE and not self.sleeping:
                self.spawn()
            if boundary == frame + 1 and self.started and not self.ended:
                for attr, rate, margin in (('gravity', 'gincrease', 'gmargin'),
                        ('garbage_multiplier', 'garbageincrease', 'garbagemargin'),
                        ('garbage_cap', 'garbagecapincrease', 'garbagecapmargin')):
                    if boundary > self.options.get(margin, 0):
                        setattr(self, attr, getattr(self, attr) + self.options.get(rate, 0) / 60)

    def reroll_column(self):
        margin = 2 if self.options.get('messiness_center', False) else 0
        width = 10 - 2 * margin
        if self.options.get('messiness_nosame') and self.last_column is not None:
            col = margin + math.floor(self.rngex.next_float() * (width - 1))
            if col >= self.last_column:
                col += 1
        else:
            col = margin + math.floor(self.rngex.next_float() * width)
        self.last_column = col
        return col

    def send_attack(self, amount):
        if not self.options.get('hasgarbage', False):
            return
        self.total_attack += amount
        cancel = amount
        if self.rules.garbageblocking != 'none':
            cancel += math.floor((self.rules.cancelmultiplier - 1) * amount)
            if len(self.placements) + 1 <= self.rules.openerphase and sum(g['amt'] for g in self.pending) >= self.total_sent:
                cancel += amount
            while cancel > 0 and self.pending:
                g = self.pending[0]
                take = min(cancel, g['amt'])
                # Normal attack is consumed before the opener bonus.
                amount -= min(amount, take)
                g['amt'] -= take
                cancel -= take
                if not g['amt']:
                    self.pending.pop(0)
                    if self.rngex.next_float() < self.options.get('messiness_change', 1):
                        self.reroll_column()
                        self.column_changed = True
        if amount > 0:
            self.total_sent += amount
            self.interaction_id += 1
            self.outgoing.append({'iid': self.interaction_id, 'amt': amount})

    def tank(self):
        cap = math.floor(min(self.garbage_cap, self.options.get('garbagecapmax', 40)))
        count = 0
        # Inactive packets are temporarily removed by the client and appended
        # after the remaining active packets. This also determines cancellation
        # and RNG order when network confirmations arrive out of order.
        active = [g for g in self.pending if g['ready'] <= self.time + 1e-8]
        self.pending = active + [g for g in self.pending if g not in active]
        for g in list(self.pending):
            if g['ready'] > self.time + 1e-8:
                continue
            while g['amt'] > 0 and count < cap:
                g['amt'] -= 1
                if g.get('column') is not None:
                    column = g['column']
                elif self.last_column is None or self.rngex.next_float() < self.options.get('messiness_inner', 0):
                    column = self.last_column
                    if not self.column_changed:
                        column = self.reroll_column()
                        self.column_changed = True
                else:
                    column = self.last_column
                self.board.push_garbage(1, column)
                self.column_changed = False
                count += 1
                if g['amt'] == 0:
                    self.pending.remove(g)
                    if self.rngex.next_float() < self.options.get('messiness_change', 1):
                        self.reroll_column()
                        self.column_changed = True
            if count >= cap:
                break
        return count

    def lock(self):
        if self.topped_out or self.active_piece == PieceType.NONE:
            return
        piece, x, y, rot = self.active_piece, self.active_x, self.y_int, self.active_rot
        result = self.board.lock_piece(piece, x, y, rot, self.last_rotation, self.last_kick,
            self.current_b2b, self.current_combo, self.effective_rules(), spin_override=self.spin_type)
        if result['tspin_type']:
            self.spins[result['tspin_type']] += 1
        self.current_b2b, self.current_combo = result['next_b2b'], result['next_combo']
        self.total_lines += result['lines_cleared']
        self.total_garbage_cleared += result['garbage_cleared']
        surge = result['surge_attack']
        if surge:
            chunk = math.floor(surge / 3 + .5)
            for n in (chunk, chunk, surge - 2 * chunk):
                if n: self.send_attack(n)
        # PC is dispatched separately, preserving passthrough acknowledgement IDs.
        pc = math.floor(self.rules.allclear_garbage * self.effective_rules().garbagemultiplier) if result['is_pc'] else 0
        self.send_attack(result['attack_sent'] - pc)
        if pc: self.send_attack(pc)
        blocked = self.rules.garbageblocking == 'combo blocking' and (result['lines_cleared'] or result['attack_sent'])
        self.last_was_clear = result['lines_cleared'] > 0
        placed = dict(self.turn)
        placed.update(placed_piece=piece, x=x, y=y, rot=rot, hold_used=self.hold_used,
            lines_cleared=result['lines_cleared'], attack_sent=result['attack_sent'] + surge,
            tspin_type=result['tspin_type'], last_rotation=self.last_rotation,
            last_kick=self.last_kick, lock_frame=getattr(self, '_step_end', self.time), next_b2b=self.current_b2b,
            next_combo=self.current_combo)
        self.placements.append(placed)
        self.history.append((int(piece), rot, min(dx + x for dx, _ in TETROMINO_BLOCKS[piece][rot]), result['lines_cleared']))
        if not blocked:
            try:
                self.tank()
            except OverflowError:
                self.topped_out = True
        if self.capture:
            self.snapshots.append((getattr(self, '_step_end', self.time), self.board.clone()))
        self.active_piece = PieceType.NONE
        if not self.options.get('nolockout', False) and all(y + dy >= 20 for _, dy in TETROMINO_BLOCKS[piece][rot]):
            if not (result['lines_cleared'] and self.rules.clutch):
                self.topped_out = True
        wait = self.options.get('lineclear_are', 0) if result['lines_cleared'] else self.options.get('are', 0)
        self.wait_until = math.floor(getattr(self, '_step_end', self.time)) + wait
        if not self.topped_out and wait == 0:
            self.spawn()

    def event(self, event):
        typ, data = event['type'], event.get('data', {})
        if typ == 'start':
            if not self.started:
                self.started = True
                self.spawn()
            return
        if typ == 'end':
            self.ended = True
            return
        if typ == 'full':
            game = data['game']
            expected = decode_board(game['board'])
            if event.get('frame', 0) == 0:
                if [p.name.lower() for p in self.initial_bag] != game.get('bag', [])[:7]:
                    self.checkpoint_errors.append('initial bag does not match full snapshot')
                if expected.grid != self.board.grid:
                    self.checkpoint_errors.append('initial board does not match supported empty start')
            elif expected.grid != self.board.grid:
                self.checkpoint_errors.append(f"board mismatch at frame {event['frame']}")
            return
        if typ == 'ige':
            if data.get('id') in self.seen_iges:
                return
            self.seen_iges.add(data.get('id'))
            payload = data.get('data', {})
            if payload.get('type') != 'garbage':
                return
            cid = payload.get('cid')
            if data.get('type') == 'interaction':
                amt = payload.get('amt', 0)
                if self.options.get('passthrough', 'zero') in ('zero', 'consistent'):
                    ack = payload.get('ackiid', 0)
                    new_outgoing = []
                    for outgoing in self.outgoing:
                        if outgoing['iid'] <= ack:
                            continue
                        take = min(outgoing['amt'], amt)
                        outgoing['amt'] -= take
                        amt -= take
                        if outgoing['amt']: new_outgoing.append(outgoing)
                    self.outgoing = new_outgoing
                if amt > 0:
                    self.pending.append({'cid': cid, 'amt': amt, 'ready': math.inf,
                                         'column': payload.get('column')})
            elif data.get('type') == 'interaction_confirm':
                g = next((g for g in self.pending if g['cid'] == cid), None)
                if g:
                    self.total_received += g['amt']
                    # The frame counter advances before waiting callbacks run;
                    # inputs at frame F + speed can use the activated packet.
                    g['ready'] = math.floor(self.time) + self.rules.garbagespeed
            return
        if typ not in ('keydown', 'keyup') or not self.started or self.ended or self.topped_out:
            return
        key = data.get('key')
        if typ == 'keyup':
            self.keys.discard(key)
            if key in ('moveLeft', 'moveRight'):
                direction = -1 if key == 'moveLeft' else 1
                self.shifts[direction].update(held=False, das=0.)
                if self.shifts[-direction]['held']:
                    self.last_shift = -direction
                if self.handling['cancel']:
                    self.shifts[-direction].update(das=0., arr=self.handling['arr'])
            return
        self.keys.add(key)
        if key in ('moveLeft', 'moveRight'):
            direction = -1 if key == 'moveLeft' else 1
            self.last_shift = direction
            self.shifts[direction].update(held=True,
                das=self.handling['das'] - self.handling['dcd'] if data.get('hoisted') else 0.,
                arr=self.handling['arr'])
            self.shift(direction)
        elif key in ('rotateCW', 'rotateCCW', 'rotate180'):
            self.rotate({'rotateCW': 1, 'rotateCCW': 3, 'rotate180': 2}[key])
        elif key == 'hold':
            self.hold()
        elif key == 'hardDrop' and not self.sleeping and self.safelock == 0:
            while self.valid(y=self.active_y - 1):
                self.active_y -= 1
            self.lock()

    def run(self):
        for event in self.replay.get('events', []):
            when = float(event.get('frame', 0))
            if event['type'] in ('keydown', 'keyup'):
                when += float(event.get('data', {}).get('subframe', 0))
            elif event['type'] == 'end':
                when += 1
            # Non-key events occur at frame pull, following any already-processed subframe.
            self.advance(max(when, self.time))
            self.event(event)
        return self

    def validation(self):
        stats = self.replay.get('results', {}).get('stats', {})
        actual = {'piecesplaced': len(self.placements), 'lines': self.total_lines}
        expected = {k: stats[k] for k in actual if k in stats}
        errors = list(self.checkpoint_errors)
        for key in ('piecesplaced', 'lines'):
            if key not in stats:
                errors.append(f'Missing required statistic: {key}')
        end = next((e for e in reversed(self.replay.get('events', [])) if e['type'] == 'end'), None)
        if end is None:
            errors.append('Missing end event: replay is incomplete')
        if (actual['piecesplaced'] or stats.get('piecesplaced', 0)) and not self.started:
            errors.append('Missing start event for a nonempty trajectory')
        final_rows = (end or {}).get('data', {}).get('game', {}).get('board')
        board_checked = False
        if final_rows is not None:
            try:
                final_board = decode_board(final_rows)
                board_checked = True
                if final_board.grid != self.board.grid:
                    errors.append('final board does not match end snapshot')
            except (ValueError, TypeError) as exc:
                errors.append(f'Invalid final board: {exc}')
        for k, value in expected.items():
            if actual[k] != value:
                errors.append(f'{k}: reconstructed={actual[k]}, recorded={value}')
        if self.options.get('hasgarbage'):
            if final_rows is None:
                errors.append('Missing final board for a garbage-enabled replay')
            garbage = stats.get('garbage', {})
            for key, value in {'attack': self.total_attack, 'sent': self.total_sent,
                    'received': self.total_received, 'cleared': self.total_garbage_cleared}.items():
                actual[key] = value
                if key in garbage:
                    expected[key] = garbage[key]
                    if value != garbage[key]:
                        errors.append(f'{key}: reconstructed={value}, recorded={garbage[key]}')
                else:
                    errors.append(f'Missing required garbage statistic: {key}')
        return {'verified': bool(expected) and not errors, 'actual': actual,
                'expected': expected, 'errors': errors, 'final_board_checked': board_checked}
