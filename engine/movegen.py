"""Reachable macro actions, including hold and distinct spin outcomes."""
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional
from .pieces import PieceType, SPAWN_COORDS, TETROMINO_BLOCKS
from .srs_plus import is_valid_position, try_rotation, spawn_position
from .board import TetrisBoard
from .rules import GameRules


@dataclass
class CandidateMove:
    piece: PieceType
    rot: int
    x: int
    y: int
    hold_used: bool
    lines_cleared: int
    tspin_type: Optional[str]
    is_pc: bool
    attack_sent: int
    board_height: float
    holes: float
    bumpiness: float
    col_deltas: List[float]
    next_combo: int = -1
    next_b2b: int = 0
    last_rotation: bool = False
    last_kick: int = 0
    path: tuple = field(default_factory=tuple)

    @property
    def phys_x(self):
        return min(self.x + dx for dx, _ in TETROMINO_BLOCKS[self.piece][self.rot])

    def to_feature_vector_v1(self):
        return [float(self.lines_cleared), {'full': 1., 'mini': .5}.get(self.tspin_type, 0.),
                float(self.next_b2b > 0), float(max(0, self.next_combo)),
                float(self.attack_sent), self.board_height, self.holes, self.bumpiness]


def generate_reachable_placements(board: TetrisBoard, piece: PieceType,
        hold_used=False, current_b2b=0, current_combo=-1, rules=None,
        spawn_y=None, can_clutch=False):
    if piece == PieceType.NONE:
        return []
    rules = rules or GameRules(b2b_mode='chaining')
    spawn = spawn_position(piece, board.grid,
        can_clutch=can_clutch and rules.clutch, spawn_y=spawn_y)
    if spawn is None:
        return []
    sx, sy = spawn
    # Above the tallest block + four rows the field is empty. Descending through
    # that empty region first preserves reachability and avoids exploring it.
    original_sy = sy
    sy = min(sy, max(board.get_column_heights()) + 4)
    start = (sx, sy, 0, False, 0)
    queue = deque([(start, ('down',) * (original_sy - sy))])
    visited = {start}
    resting = {}
    while queue:
        (x, y, rot, last_rot, kick), path = queue.popleft()
        can_drop = is_valid_position(piece, rot, x, y - 1, board.grid)
        if not can_drop:
            spin = board.check_spin(piece, x, y, rot, last_rot, kick, rules)
            resting.setdefault((rot, x, y, spin), (last_rot, kick, path))
        transitions = []
        for dx, name in ((-1, 'moveLeft'), (1, 'moveRight')):
            if is_valid_position(piece, rot, x + dx, y, board.grid):
                transitions.append(((x + dx, y, rot, False, 0), name))
        if can_drop:
            transitions.append(((x, y - 1, rot, False, 0), 'down'))
        if piece != PieceType.NONE:
            for diff, name in ((1, 'rotateCW'), (3, 'rotateCCW'), (2, 'rotate180')):
                if diff == 2 and not rules.allow180:
                    continue
                nr = (rot + diff) % 4
                res = try_rotation(piece, rot, nr, x, y, board.grid)
                if res:
                    nx, ny, ki = res
                    # Client kick index 3 (index 4 including the basic test)
                    # upgrades mini spins, including 180-degree rotations.
                    transitions.append(((nx, ny, nr, True, 4 if ki == 4 else 0), name))
        for state, name in transitions:
            if state not in visited:
                visited.add(state)
                queue.append((state, path + (name,)))
    heights = board.get_column_heights()
    candidates = []
    for (rot, x, y, spin), (last_rot, kick, path) in resting.items():
        sim = board.clone()
        result = sim.lock_piece(piece, x, y, rot, last_rot, kick,
                                current_b2b, current_combo, rules)
        features = sim.extract_features()
        candidates.append(CandidateMove(piece, rot, x, y, hold_used,
            result['lines_cleared'], spin, result['is_pc'],
            result['attack_sent'] + result['surge_attack'],
            features['max_height'], features['holes'], features['bumpiness'],
            [features['col_heights'][i] - heights[i] for i in range(10)],
            result['next_combo'], result['next_b2b'], last_rot, kick,
            (('hold',) if hold_used else ()) + path + ('hardDrop',)))
    return candidates


def generate_decision_candidates(board, current_piece, hold_piece=PieceType.NONE,
        next_queue=(), current_b2b=0, current_combo=-1, rules=None,
        can_hold=True, can_clutch=False):
    result = generate_reachable_placements(board, current_piece, False,
        current_b2b, current_combo, rules, can_clutch=can_clutch)
    # A blocked current spawn ends the game before hold can rescue it.
    if result and can_hold:
        held = hold_piece if hold_piece != PieceType.NONE else next_queue[0] if next_queue else PieceType.NONE
        result.extend(generate_reachable_placements(board, held, True,
            current_b2b, current_combo, rules, can_clutch=can_clutch))
    return result


def match_candidate(candidates, piece, rot, x, y, hold_used, spin_type):
    return next((i for i, c in enumerate(candidates)
                 if (c.piece, c.rot, c.x, c.y, c.hold_used, c.tspin_type) ==
                    (piece, rot, x, y, hold_used, spin_type)), None)
