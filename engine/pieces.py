"""
TETR.IO Tetromino definitions, bounding box shapes, and color/ID mappings.
"""
from enum import IntEnum
from typing import Dict, List, Tuple

class PieceType(IntEnum):
    I = 0
    O = 1
    T = 2
    S = 3
    Z = 4
    J = 5
    L = 6
    NONE = 7

# Piece name to enum
PIECE_CHARS = ["I", "O", "T", "S", "Z", "J", "L"]
CHAR_TO_PIECE = {c: PieceType(i) for i, c in enumerate(PIECE_CHARS)}

# Tetromino shapes in 4 orientations: 0 (Spawn), 1 (R, CW 90), 2 (180), 3 (L, CCW 90)
# Expressed as relative (dx, dy) coordinates from bounding box center / origin.
# TETR.IO uses SRS standard bounding boxes:
# - I: 4x4 box
# - O: 2x2 box (or 3x3 with fixed coords)
# - T, S, Z, J, L: 3x3 box
# In our coordinate system: (x, y) where x: 0~9, y: 0 is bottom, increasing upwards.

TETROMINO_BLOCKS: Dict[PieceType, Dict[int, List[Tuple[int, int]]]] = {
    PieceType.I: {
        0: [(0, 2), (1, 2), (2, 2), (3, 2)],  # Spawn (Horizontal)
        1: [(2, 0), (2, 1), (2, 2), (2, 3)],  # R (Vertical)
        2: [(0, 1), (1, 1), (2, 1), (3, 1)],  # 180 (Horizontal)
        3: [(1, 0), (1, 1), (1, 2), (1, 3)],  # L (Vertical)
    },
    PieceType.O: {
        0: [(0, 0), (1, 0), (0, 1), (1, 1)],
        1: [(0, 0), (1, 0), (0, 1), (1, 1)],
        2: [(0, 0), (1, 0), (0, 1), (1, 1)],
        3: [(0, 0), (1, 0), (0, 1), (1, 1)],
    },
    PieceType.T: {
        0: [(0, 1), (1, 1), (2, 1), (1, 2)],  # Pointing UP
        1: [(1, 0), (1, 1), (2, 1), (1, 2)],  # Pointing RIGHT
        2: [(1, 0), (0, 1), (1, 1), (2, 1)],  # Pointing DOWN
        3: [(1, 0), (0, 1), (1, 1), (1, 2)],  # Pointing LEFT
    },
    PieceType.S: {
        0: [(0, 1), (1, 1), (1, 2), (2, 2)],
        1: [(1, 1), (2, 0), (1, 2), (2, 1)],
        2: [(0, 0), (1, 0), (1, 1), (2, 1)],
        3: [(0, 1), (1, 0), (0, 2), (1, 1)],
    },
    PieceType.Z: {
        0: [(0, 2), (1, 2), (1, 1), (2, 1)],
        1: [(1, 0), (2, 1), (1, 1), (2, 2)],
        2: [(0, 1), (1, 1), (1, 0), (2, 0)],
        3: [(0, 0), (1, 1), (0, 1), (1, 2)],
    },
    PieceType.J: {
        0: [(0, 2), (0, 1), (1, 1), (2, 1)],
        1: [(1, 2), (2, 2), (1, 1), (1, 0)],
        2: [(0, 1), (1, 1), (2, 1), (2, 0)],
        3: [(1, 2), (1, 1), (1, 0), (0, 0)],
    },
    PieceType.L: {
        0: [(2, 2), (0, 1), (1, 1), (2, 1)],
        1: [(1, 2), (1, 1), (1, 0), (2, 0)],
        2: [(0, 1), (1, 1), (2, 1), (0, 0)],
        3: [(0, 2), (1, 2), (1, 1), (1, 0)],
    },
}

# Standard TETR.IO spawn offsets on a 10x40 board
# Pieces spawn at top visible row (typically y=20 or 21 depending on coordinate zero)
SPAWN_COORDS: Dict[PieceType, Tuple[int, int]] = {
    PieceType.I: (3, 19),
    PieceType.O: (4, 21),
    PieceType.T: (3, 20),
    PieceType.S: (3, 20),
    PieceType.Z: (3, 20),
    PieceType.J: (3, 20),
    PieceType.L: (3, 20),
}
