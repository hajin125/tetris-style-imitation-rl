"""
SRS and SRS+ Kick Tables and Rotation System for TETR.IO.
Implements:
1. Standard Guideline SRS kicks (90 deg CW, 90 deg CCW)
2. SRS+ Symmetrical I-piece kicks
3. TETR.IO 180-degree rotation kicks
"""
from typing import Dict, List, Optional, Tuple
from .pieces import PieceType, TETROMINO_BLOCKS, SPAWN_COORDS

# Wall kicks are represented as (dx, dy).
# Coordinates: x positive RIGHT, y positive UP.

# 1. Standard JLSTZ 90-degree kicks
KICKS_JLSTZ_90: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 1): [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
    (1, 0): [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
    (1, 2): [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
    (2, 1): [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
    (2, 3): [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
    (3, 2): [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
    (3, 0): [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
    (0, 3): [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
}

# 2. SRS+ Symmetrical I-piece 90-degree kicks (TETR.IO SRS+ modification)
KICKS_I_SRS_PLUS_90: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 1): [(0, 0), (1, 0), (-2, 0), (-2, -1), (1, 2)],
    (1, 0): [(0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)],
    (1, 2): [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],
    (2, 1): [(0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)],
    (2, 3): [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],
    (3, 2): [(0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)],
    (3, 0): [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],
    (0, 3): [(0, 0), (-1, 0), (2, 0), (2, -1), (-1, 2)],
}

# 3. TETR.IO SRS+ 180-degree kicks
# JLSTZ 180 kicks
KICKS_JLSTZ_180: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 2): [(0, 0), (0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)],
    (2, 0): [(0, 0), (0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)],
    (1, 3): [(0, 0), (1, 0), (1, 2), (1, 1), (0, 2), (0, 1)],
    (3, 1): [(0, 0), (-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)],
}

# I 180 kicks
KICKS_I_180: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 2): [(0, 0), (0, 1)],
    (2, 0): [(0, 0), (0, -1)],
    (1, 3): [(0, 0), (1, 0)],
    (3, 1): [(0, 0), (-1, 0)],
}


def get_kick_table(piece: PieceType, from_rot: int, to_rot: int) -> List[Tuple[int, int]]:
    """
    TETR.IO SRS+ 룰에 따른 킥 테이블 반환.
    O 미노는 회전해도 형태 변화가 없으므로 [(0, 0)] 반환.
    """
    if piece == PieceType.O:
        return [(0, 0)]
    
    rot_diff = (to_rot - from_rot) % 4
    
    # 180도 회전
    if rot_diff == 2:
        if piece == PieceType.I:
            return KICKS_I_180.get((from_rot, to_rot), [(0, 0)])
        else:
            return KICKS_JLSTZ_180.get((from_rot, to_rot), [(0, 0)])
            
    # 90도 CW (rot_diff == 1) 또는 90도 CCW (rot_diff == 3)
    if piece == PieceType.I:
        return KICKS_I_SRS_PLUS_90.get((from_rot, to_rot), [(0, 0)])
    else:
        return KICKS_JLSTZ_90.get((from_rot, to_rot), [(0, 0)])


def is_valid_position(
    piece: PieceType,
    rot: int,
    x: int,
    y: int,
    grid: List[List[int]],
    board_width: int = 10,
    board_height: int = 40
) -> bool:
    """
    해당 (x, y, rot)에 피스를 배치할 수 있는지 충돌 검사 (0: 빈칸, 1: 블록)
    """
    blocks = TETROMINO_BLOCKS[piece][rot]
    for dx, dy in blocks:
        bx = x + dx
        by = y + dy
        # 경계 검사
        if bx < 0 or bx >= board_width or by < 0 or by >= board_height:
            return False
        # 보드 내 기존 블록과 충돌 검사
        if grid[by][bx] != 0:
            return False
    return True


def spawn_position(piece, grid, *, can_clutch=False, spawn_y=None):
    """The same spawn collision and clutch limits for replay and macro actions."""
    if piece == PieceType.NONE:
        return None
    x, y = SPAWN_COORDS[piece]
    if spawn_y is not None:
        y = spawn_y
    if can_clutch:
        while not is_valid_position(piece, 0, x, y, grid) and y < 36:
            y += 1
    return (x, y) if is_valid_position(piece, 0, x, y, grid) else None


def try_rotation(
    piece: PieceType,
    from_rot: int,
    to_rot: int,
    x: int,
    y: int,
    grid: List[List[int]]
) -> Optional[Tuple[int, int, int]]:
    """
    SRS+ 킥 테이블을 순회하며 회전 성공 여부 확인.
    성공 시: (new_x, new_y, kick_index) 반환.
    실패(회전 불가) 시: None 반환.
    """
    kicks = get_kick_table(piece, from_rot, to_rot)
    for kick_idx, (kx, ky) in enumerate(kicks):
        nx = x + kx
        ny = y + ky
        if is_valid_position(piece, to_rot, nx, ny, grid):
            return (nx, ny, kick_idx)
    return None
