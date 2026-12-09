"""Stateful legal solo and 1v1 Season 2 playback, shared by the browser and offline evaluation."""
from collections import deque
from dataclasses import asdict, replace
import heapq
import math
import random
from engine import GameRules, PieceType, TetrisBoard, TETROMINO_BLOCKS
from engine.rng import BagGenerator
from inference import decision_sample, rank_actions, action_dict
from baselines import candidate_score
from rl_env.fast_board import (
    SEASON2_LEAGUE_RULES,
    FastBoard,
    _BLOCKS,
    _KICKS,
    _check_spin,
    _is_valid,
    _spawn_pos,
)
from rl_env.tetrio_1v1 import HeuristicOpponent, PlayerState


_PIECE_NAMES = ('I', 'O', 'T', 'S', 'Z', 'J', 'L')


def _has_overhang(rows, piece: int, rot: int, x: int, y: int) -> bool:
    for dx, dy in _BLOCKS[piece][rot]:
        cx = x + dx
        cy = y + dy
        if 0 <= cx < 10:
            bit = 1 << cx
            for yy in range(max(0, cy + 1), 40):
                if rows[yy] & bit:
                    return True
    return False


def _piece_max_dy(piece: int, rot: int) -> int:
    return max(dy for _, dy in _BLOCKS[piece][rot])


def trace_move_keyframes(
    before_rows,
    piece: int,
    target_rot: int,
    target_x: int,
    target_y: int,
    target_spin,
    rules: GameRules = SEASON2_LEAGUE_RULES,
    can_clutch: bool = False,
):
    """Reconstruct authentic Jstris/TETR.IO discrete integer-grid input sequence.

    Every frame is a legal integer-grid state `{cells, rot, action, kick}`:
      - Normal open-sky placements: top spawn -> finesse rotate -> 1-cell horizontal shifts -> hard_drop.
      - Spins & overhang tucks: finesse-weighted Dijkstra (top shift/rot -> straight soft drop ->
        pocket tuck -> discrete SRS+ spin/kick on the integer grid).
    """
    if piece < 0 or piece > 6:
        return None

    spawn = _spawn_pos(before_rows, piece, can_clutch, rules.clutch)
    if spawn is None:
        return None
    sx, sy = spawn

    # Start at the top of the 20-row visible matrix when the sky is clear (like Jstris/TETR.IO)
    vis_y = min(sy, 19 - _piece_max_dy(piece, 0))
    if vis_y < sy:
        clear_down = True
        for yy in range(sy, vis_y - 1, -1):
            if not _is_valid(before_rows, piece, 0, sx, yy):
                clear_down = False
                break
        if clear_down:
            sy = vis_y

    kicks_tbl = _KICKS[piece]
    overhang = _has_overhang(before_rows, piece, target_rot, target_x, target_y)

    # Fast path: clean open-sky Hard Drop (authentic top finesse -> hard drop)
    if target_spin is None and not overhang:
        steps = [(sx, sy, 0, 'spawn', 0)]
        cx, cy, cr = sx, sy, 0
        ok = True
        # 1. Rotate at top if needed (O-piece never needs rotation)
        if target_rot != 0 and piece != 1:
            rotated = False
            if rules.allow180 or target_rot in (1, 3):
                for k, (kx, ky) in enumerate(kicks_tbl[0][target_rot]):
                    nx, ny = cx + kx, cy + ky
                    if _is_valid(before_rows, piece, target_rot, nx, ny):
                        cx, cy, cr = nx, ny, target_rot
                        steps.append((cx, cy, cr, 'rot', k))
                        rotated = True
                        break
            if not rotated and target_rot == 2:
                for step_r in (1, 2):
                    step_ok = False
                    for k, (kx, ky) in enumerate(kicks_tbl[cr][step_r]):
                        nx, ny = cx + kx, cy + ky
                        if _is_valid(before_rows, piece, step_r, nx, ny):
                            cx, cy, cr = nx, ny, step_r
                            steps.append((cx, cy, cr, 'rot', k))
                            step_ok = True
                            break
                    if not step_ok:
                        ok = False
                        break
            elif not rotated:
                ok = False
        # 2. Shift horizontally 1 cell at a time at top
        if ok:
            dx = 1 if target_x > cx else -1
            act = 'right' if dx > 0 else 'left'
            while cx != target_x:
                if not _is_valid(before_rows, piece, cr, cx + dx, cy):
                    ok = False
                    break
                cx += dx
                steps.append((cx, cy, cr, act, 0))
        # 3. Verify uninterrupted vertical hard drop to target_y
        if ok and cy >= target_y:
            for yy in range(cy - 1, target_y - 1, -1):
                if not _is_valid(before_rows, piece, cr, cx, yy):
                    ok = False
                    break
            if ok:
                if cy > target_y:
                    steps.append((target_x, target_y, cr, 'hard_drop', 0))
                return [
                    {
                        'cells': [[x + bx, y + by] for bx, by in _BLOCKS[piece][r]],
                        'rot': int(r),
                        'action': a,
                        'kick': int(k),
                    }
                    for (x, y, r, a, k) in steps
                ]

    # General path (Spins, Overhang Tucks, or High-Stack Navigation):
    # Finesse-weighted Dijkstra so pieces align at top -> drop cleanly -> tuck/spin on integer grid.
    start = (sx, sy, 0)
    top_zone_y = sy
    rot_dirs = (1, 3, 2) if rules.allow180 else (1, 3)
    spinbonuses = rules.spinbonuses

    dist = {start: 0.0}
    parent = {start: None}  # state -> (prev_state, act, kick)
    pq = [(0.0, sx, sy, 0, 'spawn')]

    best_spin_cost = float('inf')
    best_spin_edge = None  # (prev_state, 'rot', k)
    found_non_spin = False

    while pq:
        cost, x, y, r, prev_act = heapq.heappop(pq)
        state = (x, y, r)
        if cost > dist.get(state, float('inf')) + 1e-9:
            continue
        if target_spin is not None and cost >= best_spin_cost:
            break
        if target_spin is None and x == target_x and y == target_y and r == target_rot:
            found_non_spin = True
            break

        below_top = y < top_zone_y

        # 1. Soft Drop / Left / Right (prefer top alignment first & grouped straight runs)
        for nx, ny, act in ((x, y - 1, 'drop'), (x - 1, y, 'left'), (x + 1, y, 'right')):
            if not _is_valid(before_rows, piece, r, nx, ny):
                continue
            step_c = 1.0
            if act != 'drop' and below_top:
                step_c += 0.25
            if prev_act != 'spawn' and act != prev_act:
                step_c += 0.04
            nc = cost + step_c
            ns = (nx, ny, r)
            if nc + 1e-9 < dist.get(ns, float('inf')):
                dist[ns] = nc
                parent[ns] = (state, act, 0)
                heapq.heappush(pq, (nc, nx, ny, r, act))

        # 2. Discrete SRS+ Rotations (CW, CCW, 180)
        for dr in rot_dirs:
            nr = (r + dr) & 3
            for k, (kx, ky) in enumerate(kicks_tbl[r][nr]):
                nx, ny = x + kx, y + ky
                if _is_valid(before_rows, piece, nr, nx, ny):
                    step_c = 1.0 + (0.25 if below_top else 0.0) + (0.04 if prev_act not in ('spawn', 'rot') else 0.0)
                    nc = cost + step_c
                    if target_spin is not None and nx == target_x and ny == target_y and nr == target_rot:
                        sp = _check_spin(before_rows, piece, nx, ny, nr, True, k, spinbonuses)
                        if sp == target_spin and nc < best_spin_cost:
                            best_spin_cost = nc
                            best_spin_edge = (state, 'rot', k)
                    ns = (nx, ny, nr)
                    if nc + 1e-9 < dist.get(ns, float('inf')):
                        dist[ns] = nc
                        parent[ns] = (state, 'rot', k)
                        heapq.heappush(pq, (nc, nx, ny, nr, 'rot'))
                    break

    raw = []
    if target_spin is not None:
        if best_spin_edge is None:
            return None
        prev_s, act, k = best_spin_edge
        raw.append((target_x, target_y, target_rot, act, k))
        cur = prev_s
    else:
        target_s = (target_x, target_y, target_rot)
        if not found_non_spin and target_s not in parent:
            return None
        cur = target_s

    while cur is not None:
        info = parent[cur]
        if info is None:
            raw.append((cur[0], cur[1], cur[2], 'spawn', 0))
            break
        prev_s, act, k = info
        raw.append((cur[0], cur[1], cur[2], act, k))
        cur = prev_s
    raw.reverse()
    if len(raw) < 2:
        return None

    # If a non-spin tuck ends with a vertical drop of >= 2 rows straight to floor, snap as hard_drop
    if target_spin is None and raw[-1][3] == 'drop':
        j = len(raw) - 1
        while j > 0 and raw[j][3] == 'drop':
            j -= 1
        if len(raw) - 1 - j >= 2:
            raw = raw[: j + 1] + [(target_x, target_y, target_rot, 'hard_drop', 0)]

    return [
        {
            'cells': [[x + bx, y + by] for bx, by in _BLOCKS[piece][r]],
            'rot': int(r),
            'action': act,
            'kick': int(k),
        }
        for (x, y, r, act, k) in raw
    ]


def format_clear_label(lines: int, spin, is_pc: bool, piece_id: int) -> str:
    if is_pc:
        return 'PERFECT CLEAR'
    if lines <= 0:
        return ''
    pname = _PIECE_NAMES[piece_id] if 0 <= piece_id < 7 else 'T'
    if spin == 'full':
        names = {1: 'SINGLE', 2: 'DOUBLE', 3: 'TRIPLE', 4: 'QUAD'}
        return f'{pname}-SPIN {names.get(min(lines, 4), "")}'.strip()
    if spin == 'mini':
        suffix = '' if lines == 1 else (' DOUBLE' if lines == 2 else ' TRIPLE')
        return f'{pname}-SPIN MINI{suffix}'
    return {1: 'SINGLE', 2: 'DOUBLE', 3: 'TRIPLE', 4: 'QUAD'}.get(min(lines, 4), '')


def surge_charge_value(b2b: int, rules: GameRules = SEASON2_LEAGUE_RULES) -> int:
    if rules.b2b_mode == 'charging' and b2b > rules.b2bcharge_at:
        return int(math.floor((b2b - rules.b2bcharge_at + rules.b2bcharge_base) * rules.garbagemultiplier))
    return 0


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
        self._spike_events = deque()
        self._spike_dry = 0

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
                if hasattr(self.model, 'select_move_raw'):
                    from rl_env.fast_board import FastBoard
                    fb = FastBoard.from_grid(self.board.grid)
                    nxt = [int(p) for p in self.bag.peek_next(5)]
                    bp, brot, bx, by, bhold, bspin, _ = self.model.select_move_raw(
                        fb, int(self.current), int(self.held), nxt,
                        self.b2b, self.combo, 0.0,
                        mult=float(self.rules.garbagemultiplier), can_clutch=bool(self.last_clear),
                    )
                    spin_str = 'full' if bspin == 2 else ('mini' if bspin == 1 else None)
                    chosen_idx = 0
                    for i, c in enumerate(sample.candidates):
                        if (int(c.piece) == bp and c.rot == brot and c.x == bx and c.y == by
                                and bool(c.hold_used) == bool(bhold) and c.tspin_type == spin_str):
                            chosen_idx = i
                            break
                    else:
                        for i, c in enumerate(sample.candidates):
                            if (int(c.piece) == bp and c.x == bx and c.y == by
                                    and bool(c.hold_used) == bool(bhold) and (bp == 1 or c.rot == brot)):
                                chosen_idx = i
                                break
                    self._ranked = [(sample.candidates[chosen_idx], 1.0)]
                elif getattr(self.model, 'feature_variant', None) == 'observed_board_memory_v4':
                    self._ranked = self.ranker(self.model, sample, 3, completed_pieces=self.count,
                                              board_history=list(self.board_history))
                elif getattr(self.model, 'feature_variant', None) == 'observed_bag_v3' or getattr(self.model, 'feature_schema', 3) == 4:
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
        can_clutch_before = bool(self.last_clear)
        b2b_before = self.b2b
        if chosen.hold_used:
            self.holds += 1
            old = self.current
            self.current = self.bag.next_piece() if self.held == PieceType.NONE else self.held
            self.held = old
        if self.current != chosen.piece:
            raise AssertionError('Hold/queue state diverged from selected candidate')
        before_rows = FastBoard.from_grid(before).rows
        move_path = trace_move_keyframes(
            before_rows, int(chosen.piece), chosen.rot, chosen.x, chosen.y,
            chosen.tspin_type, self.rules, can_clutch_before,
        )
        stamped = [row[:] for row in before]
        for dx, dy in TETROMINO_BLOCKS[chosen.piece][chosen.rot]:
            bx, by = chosen.x + dx, chosen.y + dy
            if 0 <= bx < 10 and 0 <= by < 40:
                stamped[by][bx] = int(chosen.piece) + 1
        cleared_rows = [y for y in range(40) if all(cell != 0 for cell in stamped[y])]
        result = self.board.lock_piece(self.current, chosen.x, chosen.y, chosen.rot,
            chosen.last_rotation, chosen.last_kick, self.b2b, self.combo, self.rules)
        if (result['lines_cleared'], result['tspin_type'], result['attack_sent'] + result['surge_attack']) != (
                chosen.lines_cleared, chosen.tspin_type, chosen.attack_sent):
            raise AssertionError('Candidate transition diverged from game')
        self.count += 1
        self.lines += chosen.lines_cleared
        self.attack += chosen.attack_sent
        self.b2b, self.combo = result['next_b2b'], result['next_combo']
        if chosen.attack_sent > 0:
            if self.combo >= 1 or (self._spike_dry <= 1 and self._spike_events):
                if self.combo < 1:
                    while self._spike_events and (self.count - self._spike_events[0][0]) > 8:
                        self._spike_events.popleft()
                self._spike_events.append((self.count, int(chosen.attack_sent)))
            else:
                self._spike_events = deque([(self.count, int(chosen.attack_sent))])
            self._spike_dry = 0
            spike_show = sum(a for _, a in self._spike_events)
        else:
            if chosen.lines_cleared == 0:
                self._spike_dry += 1
                if self._spike_dry >= 2:
                    self._spike_events.clear()
            spike_show = 0
        self.history.append((int(self.current), chosen.rot, chosen.phys_x, chosen.lines_cleared))
        self.board_history.append(before)
        self.last_clear = chosen.lines_cleared > 0
        self.last_move = action_dict(chosen, probability)
        self.last_move['cells'] = [[chosen.x + dx, chosen.y + dy]
                                   for dx, dy in TETROMINO_BLOCKS[chosen.piece][chosen.rot]]
        self.last_move['before_board'] = before
        self.last_move['move_path'] = move_path
        self.last_move['cleared_rows'] = cleared_rows
        self.last_move['b2b_before'] = b2b_before
        self.last_move['b2b'] = self.b2b
        self.last_move['b2b_broken'] = bool(b2b_before > 0 and chosen.lines_cleared > 0 and self.b2b == 0)
        self.last_move['combo'] = self.combo
        self.last_move['surge_attack'] = int(result['surge_attack'])
        self.last_move['is_pc'] = bool(result['is_pc'])
        self.last_move['clear_label'] = format_clear_label(
            chosen.lines_cleared, chosen.tspin_type, bool(result['is_pc']), int(chosen.piece)
        )
        self.last_move['spike_total'] = int(spike_show)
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
                'surge_charge': surge_charge_value(self.b2b, self.rules),
                'last_move': self.last_move, 'candidates': candidates, 'game_over': self.termination is not None}


class Battle1v1Game:
    """Live TETR.IO Season 2 1v1 arena game supporting any pair of neural (v3/v4) or heuristic models."""

    def __init__(
        self,
        models,
        labels,
        seed=42,
        max_pieces=400,
        pps=(3.5, 3.5),
        temperatures=(0.0, 0.0),
        rules=None,
        margin_time_sec=60.0,
        margin_rate=0.02,
    ):
        if type(seed) is not int or not 0 <= seed < 2**31 or type(max_pieces) is not int or max_pieces <= 0:
            raise ValueError('seed must be a nonnegative 31-bit integer and max_pieces positive')
        self.seed = seed
        self.max_pieces = max_pieces
        self.rules = rules or SEASON2_LEAGUE_RULES
        self.margin_time_sec = float(margin_time_sec)
        self.margin_rate = float(margin_rate)
        self.models = list(models)  # each is torch.nn.Module or HeuristicOpponent
        self.labels = list(labels)
        self.temperatures = [max(0.0, float(t)) for t in temperatures]
        self.rng = random.Random(seed ^ 0x13579BDF)

        bag_seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        if bag_seed == 0:
            bag_seed = 42
        self.players = [
            PlayerState(bag_seed, float(pps[0]), self.rules),
            PlayerState(bag_seed, float(pps[1]), self.rules),
        ]
        self.players[0].next_time = 0.0
        self.players[1].next_time = 0.001
        self.color_grids = [[[0] * 10 for _ in range(40)], [[0] * 10 for _ in range(40)]]
        self.spike_events = [deque(), deque()]
        self.spike_dry = [0, 0]
        self.last_attack_times = [-999.0, -999.0]
        self.time_sec = 0.0
        self.winner = None
        self.game_over = False
        self.last_actor = None
        self.last_event = None
        self._top_cands = [[], []]
        self._sync_candidates(0)
        self._sync_candidates(1)

    def _effective_rules(self, time_sec: float) -> GameRules:
        if time_sec <= self.margin_time_sec or self.margin_rate <= 0:
            return self.rules
        mult = self.rules.garbagemultiplier + (time_sec - self.margin_time_sec) * self.margin_rate
        return replace(self.rules, garbagemultiplier=mult)

    def _sync_candidates(self, side: int):
        rules = self._effective_rules(self.players[side].next_time)
        self.players[side].refresh_candidates(rules)

    def _select_move(self, side: int, rules: GameRules):
        import torch
        from dataset import collate_tetris_batch, ENCODED_KEYS
        from v4_features import collate_v4_batch

        actor = self.players[side]
        other = self.players[1 - side]
        model = self.models[side]
        cands = actor.candidates
        if isinstance(model, HeuristicOpponent):
            best = model.select_action(cands, actor.pending_amount())
            top = [(best, None)]
            return best, top
        if hasattr(model, 'select_action_from_player'):
            best = model.select_action_from_player(actor, rules=rules)
            top = [(best, 1.0)]
            return best, top

        use_v4 = getattr(model, 'feature_schema', 3) == 4
        obs = actor.encode_obs(other, actor.next_time * 60.0, rules=rules)
        if use_v4:
            raw = collate_v4_batch([obs])
        else:
            slim = {k: obs[k] for k in ENCODED_KEYS if k in obs}
            raw = collate_tetris_batch([slim])
        device = next(model.parameters()).device
        batch = {k: v.to(device) for k, v in raw.items()}
        with torch.inference_mode():
            out = model(**batch)
            logits = out['logits'][0]
            probs = out['probs'][0]
        temp = self.temperatures[side]
        if temp <= 1e-6:
            chosen = int(logits.argmax().item())
        else:
            scaled = torch.softmax(logits / temp, dim=-1)
            chosen = int(torch.multinomial(scaled, 1).item())
        k3 = min(3, len(cands))
        vals, idxs = probs.topk(k3)
        top = [(int(i.item()), float(v.item())) for v, i in zip(vals.cpu(), idxs.cpu())]
        return chosen, top

    def _update_color_grid(self, side: int, cand, tanked: int):
        grid = self.color_grids[side]
        color_id = int(cand.piece) + 1
        for dx, dy in TETROMINO_BLOCKS[PieceType(cand.piece)][cand.rot]:
            bx, by = cand.x + dx, cand.y + dy
            if 0 <= bx < 10 and 0 <= by < 40:
                grid[by][bx] = color_id
        cleared_rows = [y for y in range(40) if all(cell != 0 for cell in grid[y])]
        kept = [grid[y] for y in range(40) if y not in cleared_rows]
        while len(kept) < 40:
            kept.append([0] * 10)
        fb = self.players[side].board
        if tanked > 0:
            gb_bottom = [
                [8 if (fb.rows[r] & (1 << c)) else 0 for c in range(10)]
                for r in range(min(tanked, 40))
            ]
            kept = (gb_bottom + kept)[:40]
        # Guarantee exact visual parity with FastBoard bitmasks
        for y in range(40):
            row_mask = fb.rows[y]
            is_gb = bool(fb.gb_rows[y])
            row = kept[y]
            for x in range(10):
                occ = bool(row_mask & (1 << x))
                if occ and row[x] == 0:
                    row[x] = 8 if is_gb else color_id
                elif not occ and row[x] != 0:
                    row[x] = 0
        self.color_grids[side] = kept
        return cleared_rows

    def _check_terminal(self):
        p0, p1 = self.players
        if p0.topped_out and p1.topped_out:
            self.game_over = True
            self.winner = None
        elif p0.topped_out:
            self.game_over = True
            self.winner = 1
        elif p1.topped_out:
            self.game_over = True
            self.winner = 0
        elif p0.telemetry.pieces >= self.max_pieces or p1.telemetry.pieces >= self.max_pieces:
            self.game_over = True
            self.winner = None
            if not p0.termination and p0.telemetry.pieces >= self.max_pieces:
                p0.termination = 'piece_limit'
            if not p1.termination and p1.telemetry.pieces >= self.max_pieces:
                p1.termination = 'piece_limit'
        return self.game_over

    def step(self):
        if self.game_over:
            return self.snapshot()
        side = 0 if self.players[0].next_time <= self.players[1].next_time else 1
        actor = self.players[side]
        other = self.players[1 - side]
        t_sec = actor.next_time
        self.time_sec = t_sec
        rules = self._effective_rules(t_sec)
        cands = actor.refresh_candidates(rules)
        if not cands:
            self._check_terminal()
            self.last_actor = side
            self.last_event = None
            return self.snapshot()

        before_board = [row[:] for row in self.color_grids[side]]
        before_rows = actor.board.rows[:]
        can_clutch_before = bool(actor.last_clear)
        b2b_before = actor.b2b
        ready_before = actor.ready_amount(t_sec * 60.0)
        action_idx, top = self._select_move(side, rules)
        cand = cands[action_idx]
        move_path = trace_move_keyframes(
            before_rows, int(cand.piece), cand.rot, cand.x, cand.y,
            cand.tspin_type, rules, can_clutch_before,
        )
        self._top_cands[side] = [
            {
                'piece': _PIECE_NAMES[cands[i].piece],
                'hold_used': bool(cands[i].hold_used),
                'physical_x': int(cands[i].phys_x),
                'rotation': int(cands[i].rot),
                'lines': int(cands[i].lines_cleared),
                'attack': int(cands[i].attack_sent + cands[i].surge_attack),
                'probability': prob,
                'cells': [[cands[i].x + dx, cands[i].y + dy]
                          for dx, dy in TETROMINO_BLOCKS[PieceType(cands[i].piece)][cands[i].rot]],
            }
            for i, prob in top
        ]

        res = actor.apply_action(action_idx, other, t_sec * 60.0, rules)
        cleared_rows = self._update_color_grid(side, cand, res['tanked'])
        raw_atk = int(res['raw_attack'])
        surge_atk = int(cand.surge_attack)
        canceled = int(res['canceled'])
        tanked = int(res['tanked'])
        sent = int(res['attack_sent'])
        cleared = int(res['cleared'])
        combo_blocked = bool(
            rules.garbageblocking == 'combo blocking'
            and (cleared > 0 or raw_atk > 0)
            and max(0, ready_before - canceled) > 0
        )

        # Authentic TETR.IO-style burst spike counter:
        # Continues on active combo or at most 1 non-clearing setup piece within 0.85s;
        # resets after 2 dry pieces or gap > 0.85s, with 3.5s sliding burst cap outside combo.
        if raw_atk > 0:
            ev_q = self.spike_events[side]
            in_burst = (
                actor.combo >= 1
                or (self.spike_dry[side] <= 1 and (t_sec - self.last_attack_times[side]) <= 0.85 and bool(ev_q))
            )
            if in_burst:
                if actor.combo < 1:
                    while ev_q and (t_sec - ev_q[0][0]) > 3.5:
                        ev_q.popleft()
                ev_q.append((t_sec, raw_atk))
            else:
                ev_q.clear()
                ev_q.append((t_sec, raw_atk))
            self.spike_dry[side] = 0
            self.last_attack_times[side] = t_sec
            spike_show = sum(a for _, a in ev_q)
        else:
            if cleared == 0:
                self.spike_dry[side] += 1
                if self.spike_dry[side] >= 2 or (t_sec - self.last_attack_times[side]) > 0.85:
                    self.spike_events[side].clear()
            spike_show = 0

        self._check_terminal()
        self.last_actor = side
        self.last_event = {
            'side': side,
            'piece': _PIECE_NAMES[cand.piece],
            'cells': [[cand.x + dx, cand.y + dy]
                      for dx, dy in TETROMINO_BLOCKS[PieceType(cand.piece)][cand.rot]],
            'before_board': before_board,
            'move_path': move_path,
            'cleared_rows': cleared_rows,
            'hold_used': bool(cand.hold_used),
            'lines': cleared,
            'spin': cand.tspin_type,
            'is_pc': bool(cand.is_pc),
            'clear_label': format_clear_label(cleared, cand.tspin_type, bool(cand.is_pc), int(cand.piece)),
            'b2b_before': int(b2b_before),
            'b2b_after': int(actor.b2b),
            'b2b_broken': bool(b2b_before > 0 and cleared > 0 and actor.b2b == 0),
            'combo_after': int(actor.combo),
            'raw_attack': raw_atk,
            'normal_attack': int(cand.attack_sent),
            'surge_attack': surge_atk,
            'attack_sent': sent,
            'canceled': canceled,
            'tanked': tanked,
            'combo_blocked': combo_blocked,
            'garbage_cleared': int(cand.garbage_cleared),
            'spike_total': int(spike_show),
            'probability': top[0][1] if top and top[0][0] == action_idx else None,
            'ko': bool(self.game_over and self.winner is not None),
        }
        return self.snapshot()

    def _player_snapshot(self, side: int, rules: GameRules) -> dict:
        p = self.players[side]
        tel = p.telemetry
        dur_min = max(1e-6, max(self.time_sec, p.next_time, 1.0 / max(p.pps, 0.1)) / 60.0)
        raw_atk = tel.attack_sent + tel.garbage_canceled
        frame = self.time_sec * 60.0
        pending_total = p.pending_amount()
        ready_total = p.ready_amount(frame)
        return {
            'side': side,
            'label': self.labels[side],
            'board': [row[:] for row in self.color_grids[side]],
            'current_piece': int(p.current),
            'hold_piece': int(p.held),
            'next_queue': [int(x) for x in p.bag.peek_next(5)],
            'b2b': int(p.b2b),
            'combo': int(p.combo),
            'surge_charge': surge_charge_value(p.b2b, rules),
            'pending': int(pending_total),
            'ready_pending': int(ready_total),
            'pieces': int(tel.pieces),
            'lines': int(tel.lines),
            'attack_sent': int(tel.attack_sent),
            'raw_attack': int(raw_atk),
            'surge_sent': int(tel.surge_sent),
            'canceled': int(tel.garbage_canceled),
            'tanked': int(tel.garbage_tanked),
            'garbage_cleared': int(tel.garbage_cleared),
            'max_b2b': int(tel.max_b2b),
            'app': raw_atk / max(1, tel.pieces),
            'apm': raw_atk / dur_min if tel.pieces > 0 else 0.0,
            'vs': ((raw_atk + tel.garbage_cleared) / dur_min * (100.0 / 60.0)) if tel.pieces > 0 else 0.0,
            'pps': float(p.pps),
            'height': int(p.board.max_height()),
            'holes': int(p.board.holes_count()),
            'topped_out': bool(p.topped_out),
            'termination': p.termination,
            'candidates': self._top_cands[side],
        }

    def snapshot(self) -> dict:
        rules = self._effective_rules(self.time_sec)
        return {
            'seed': self.seed,
            'max_pieces': self.max_pieces,
            'time_sec': round(self.time_sec, 3),
            'multiplier': round(rules.garbagemultiplier, 2),
            'winner': self.winner,
            'game_over': self.game_over,
            'last_actor': self.last_actor,
            'last_event': self.last_event,
            'players': [self._player_snapshot(0, rules), self._player_snapshot(1, rules)],
        }
