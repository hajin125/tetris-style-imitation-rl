"""
Tetris Board Simulation and T-Spin Detection for TETR.IO.
Implements:
1. 10x40 Grid management (visible 20 + buffer 20)
2. 3-Corner T-Spin detection (Full vs Mini vs None) + 5th kick promotion
3. Line clearing and Perfect Clear (PC) detection
4. Board heuristic extraction (height, holes, bumpiness, column heights)
"""
from typing import Dict, List, Optional, Tuple
from .pieces import PieceType, TETROMINO_BLOCKS
from .damage import calculate_attack, update_b2b_and_combo
from .rules import GameRules
from .srs_plus import is_valid_position


class TetrisBoard:
    WIDTH = 10
    HEIGHT = 40
    VISIBLE_HEIGHT = 20

    def __init__(self, grid: Optional[List[List[int]]] = None):
        if grid is not None:
            if len(grid) != self.HEIGHT or any(len(row) != self.WIDTH for row in grid):
                raise ValueError("Board must have exactly 40 rows and 10 columns")
            self.grid = [row[:] for row in grid]
        else:
            # 0: 빈칸, 1~7: 피스 블록, 8: 가비지 블록
            self.grid = [[0] * self.WIDTH for _ in range(self.HEIGHT)]

    def clone(self) -> "TetrisBoard":
        return TetrisBoard(self.grid)

    def is_occupied(self, x: int, y: int) -> bool:
        """벽이나 바닥, 또는 채워진 블록이면 True 반환"""
        if x < 0 or x >= self.WIDTH or y < 0:
            return True
        if y >= self.HEIGHT:
            return False
        return self.grid[y][x] != 0

    def check_tspin(
        self,
        piece: PieceType,
        x: int,
        y: int,
        rot: int,
        last_move_was_rotation: bool,
        last_kick_index: int
    ) -> Optional[str]:
        """
        TETR.IO 공식 3-Corner T-Spin 판정.
        반환: None, 'mini', 'full'
        """
        if piece != PieceType.T or not last_move_was_rotation:
            return None

        # T 미노 중심점 좌표 (SRS 기준 3x3 박스 내 (1, 1))
        cx = x + 1
        cy = y + 1

        # 4개 대각선 모서리 좌표: (x, y)
        # rot=0(UP):    앞: (cx-1, cy+1), (cx+1, cy+1) / 뒤: (cx-1, cy-1), (cx+1, cy-1)
        # rot=1(RIGHT): 앞: (cx+1, cy+1), (cx+1, cy-1) / 뒤: (cx-1, cy+1), (cx-1, cy-1)
        # rot=2(DOWN):  앞: (cx-1, cy-1), (cx+1, cy-1) / 뒤: (cx-1, cy+1), (cx+1, cy+1)
        # rot=3(LEFT):  앞: (cx-1, cy+1), (cx-1, cy-1) / 뒤: (cx+1, cy+1), (cx+1, cy-1)
        corners = {
            "top_left": self.is_occupied(cx - 1, cy + 1),
            "top_right": self.is_occupied(cx + 1, cy + 1),
            "bottom_left": self.is_occupied(cx - 1, cy - 1),
            "bottom_right": self.is_occupied(cx + 1, cy - 1),
        }

        # 3-Corner Rule: 4모서리 중 3개 이상이 채워져 있어야 T-spin
        total_corners = sum(corners.values())
        if total_corners < 3:
            return None

        # 앞쪽 2모서리 확인 (rot 방향 기준)
        if rot == 0:
            front_count = corners["top_left"] + corners["top_right"]
        elif rot == 1:
            front_count = corners["top_right"] + corners["bottom_right"]
        elif rot == 2:
            front_count = corners["bottom_left"] + corners["bottom_right"]
        else:  # rot == 3
            front_count = corners["top_left"] + corners["bottom_left"]

        # 앞쪽 모서리 2개가 모두 채워져 있으면 정규 T-spin (Full)
        if front_count == 2:
            return "full"

        # 앞쪽 모서리가 1개만 채워졌더라도, 마지막 킥이 5번째 킥(kick_index == 4)이면 정규 T-spin으로 승격!
        # (SRS TST 킥 및 특수 킥 승격 룰)
        if last_kick_index == 4:
            return "full"

        # 그 외에는 T-Spin Mini
        return "mini"

    def check_spin(self, piece, x, y, rot, last_rotation, kick_index, rules):
        if not last_rotation or rules.spinbonuses == 'none':
            return None
        if is_valid_position(piece, rot, x, y - 1, self.grid):
            return None
        tspin = self.check_tspin(piece, x, y, rot, last_rotation, kick_index)
        if piece == PieceType.T and tspin:
            return 'mini' if rules.spinbonuses == 'mini-only' else tspin
        if piece == PieceType.T and rules.spinbonuses in ('all', 'all-mini'):
            return None
        if rules.spinbonuses == 'stupid':
            return 'full'
        if rules.spinbonuses in ('all-mini', 'all-mini+', 'all+', 'T-spins+', 'mini-only', 'all'):
            if rules.spinbonuses == 'T-spins+' and piece != PieceType.T:
                return None
            immobile = all(not is_valid_position(piece, rot, x + dx, y + dy, self.grid)
                           for dx, dy in ((-1, 0), (1, 0), (0, 1), (0, -1)))
            if immobile:
                return 'full' if rules.spinbonuses == 'all' or (rules.spinbonuses == 'all+' and piece != PieceType.T) else 'mini'
        if rules.spinbonuses not in ('T-spins', 'T-spins+', 'all-mini', 'all-mini+', 'all+', 'mini-only', 'all', 'none', 'stupid'):
            raise ValueError(f'Unsupported spin rule: {rules.spinbonuses}')
        return None

    def lock_piece(
        self,
        piece: PieceType,
        x: int,
        y: int,
        rot: int,
        last_move_was_rotation: bool = False,
        last_kick_index: int = 0,
        current_b2b: int = 0,
        current_combo: int = -1,
        rules: Optional[GameRules] = None,
        *, spin_override=Ellipsis
    ) -> Dict:
        """
        보드에 피스를 고정하고, 라인 클리어, T스핀 판정, 공격량 계산을 수행.
        반환: 시뮬레이션 결과 딕셔너리
        """
        rules = rules or GameRules(b2b_mode='chaining')
        if not is_valid_position(piece, rot, x, y, self.grid):
            raise ValueError(f'Illegal placement: {piece.name}, x={x}, y={y}, rot={rot}')
        if is_valid_position(piece, rot, x, y - 1, self.grid):
            raise ValueError('Cannot lock a piece that is not grounded')
        tspin_type = self.check_spin(piece, x, y, rot, last_move_was_rotation,
                                     last_kick_index, rules) if spin_override is Ellipsis else spin_override

        # 2. 블록 보드에 배치
        blocks = TETROMINO_BLOCKS[piece][rot]
        for dx, dy in blocks:
            bx = x + dx
            by = y + dy
            if 0 <= bx < self.WIDTH and 0 <= by < self.HEIGHT:
                self.grid[by][bx] = int(piece) + 1

        # 3. 라인 클리어 확인 및 제거
        cleared_lines = 0
        garbage_cleared = 0
        new_grid = []
        for row in self.grid:
            if all(cell != 0 for cell in row):
                cleared_lines += 1
                garbage_cleared += int(8 in row)
            else:
                new_grid.append(row)

        # 제거된 만큼 위에 빈 줄 추가
        while len(new_grid) < self.HEIGHT:
            new_grid.append([0] * self.WIDTH)
        self.grid = new_grid

        # 4. 올클리어(Perfect Clear) 검사
        is_pc = (cleared_lines > 0) and all(all(cell == 0 for cell in row) for row in self.grid)

        # 5. B2B 및 콤보 갱신
        next_b2b, next_combo = update_b2b_and_combo(
            cleared_lines, tspin_type, current_b2b, current_combo,
            is_pc, rules.allclear_b2b, rules.allclear_b2b_dupes
        )

        # 6. 공격량 계산
        attack_sent = calculate_attack(
            lines_cleared=cleared_lines,
            tspin_type=tspin_type,
            combo=max(0, next_combo),
            b2b_streak=next_b2b,
            is_perfect_clear=is_pc,
            combo_mode=rules.combo_mode, b2b_mode=rules.b2b_mode,
            allclear_garbage=rules.allclear_garbage, multiplier=rules.garbagemultiplier,
            b2b_send=rules.allclear_b2b_sends or not (is_pc and rules.allclear_b2b and next_b2b - current_b2b == rules.allclear_b2b),
            special_bonus=rules.garbagespecialbonus and garbage_cleared > 0 and (cleared_lines >= 4 or tspin_type is not None)
        )
        surge = 0
        if rules.b2b_mode == 'charging' and cleared_lines and next_b2b == 0 and current_b2b > rules.b2bcharge_at:
            import math
            surge = math.floor((current_b2b - rules.b2bcharge_at + rules.b2bcharge_base) * rules.garbagemultiplier)

        return {
            "lines_cleared": cleared_lines,
            "tspin_type": tspin_type,
            "is_pc": is_pc,
            "attack_sent": attack_sent,
            "surge_attack": surge,
            "garbage_cleared": garbage_cleared,
            "next_b2b": next_b2b,
            "next_combo": next_combo,
            "result_board": self
        }

    def push_garbage(self, amt: int, hole_x: int):
        """
        대전 가비지 라인 밑에서 밀어 올리기
        - amt: 주입할 가비지 줄 수
        - hole_x: 가비지 구멍이 위치할 열 (0~9)
        """
        if not isinstance(amt, int) or amt < 0 or not 0 <= hole_x < self.WIDTH:
            raise ValueError('Garbage requires nonnegative integer amount and a hole in 0..9')
        if amt and (amt > self.HEIGHT or any(any(row) for row in self.grid[self.HEIGHT - amt:])):
            raise OverflowError('Garbage would discard occupied rows above the board')
        for _ in range(amt):
            # 8: 가비지 블록 ID
            new_row = [8] * self.WIDTH
            if 0 <= hole_x < self.WIDTH:
                new_row[hole_x] = 0
            self.grid.insert(0, new_row)
            if len(self.grid) > self.HEIGHT:
                self.grid.pop()

    def get_column_heights(self) -> List[int]:
        """각 열(0~9)의 가장 높은 블록 높이 (0~40) 반환"""
        heights = [0] * self.WIDTH
        for x in range(self.WIDTH):
            for y in range(self.HEIGHT - 1, -1, -1):
                if self.grid[y][x] != 0:
                    heights[x] = y + 1
                    break
        return heights

    def get_holes_count(self) -> int:
        """덮여 있는 빈칸(구멍)의 총 개수"""
        holes = 0
        for x in range(self.WIDTH):
            block_found = False
            for y in range(self.HEIGHT - 1, -1, -1):
                if self.grid[y][x] != 0:
                    block_found = True
                elif block_found and self.grid[y][x] == 0:
                    holes += 1
        return holes

    def get_bumpiness(self) -> int:
        """인접한 열 사이의 높이 차이 합"""
        heights = self.get_column_heights()
        return sum(abs(heights[i] - heights[i + 1]) for i in range(self.WIDTH - 1))

    def extract_features(self) -> Dict[str, float]:
        """
        AI 모델 CandidateEncoder에 주입할 통계 특징 추출
        """
        heights = self.get_column_heights()
        max_height = max(heights)
        holes = self.get_holes_count()
        bumpiness = self.get_bumpiness()

        return {
            "max_height": float(max_height),
            "holes": float(holes),
            "bumpiness": float(bumpiness),
            "col_heights": [float(h) for h in heights]
        }
