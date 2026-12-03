"""TETR.IO v19 attack math. Combo indices use first clear=0."""
import math
from typing import Optional, Tuple

COMBO_TABLES = {
    'none': [0],
    'table': [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5],
    'classic guideline': [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5],
    'modern guideline': [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4],
}
TETRIO_COMBO_TABLE = COMBO_TABLES['table']


def get_base_damage(lines_cleared: int, tspin_type: Optional[str] = None) -> int:
    if lines_cleared < 0:
        raise ValueError('lines_cleared must be nonnegative')
    table = [0, 2, 4, 6, 10, 12] if tspin_type == 'full' else [0, 0, 1, 2, 4, 5] if tspin_type == 'mini' else [0, 0, 1, 2, 4, 5]
    return table[lines_cleared] if lines_cleared < len(table) else table[-1] + lines_cleared - 5


def get_b2b_bonus(b2b_streak: int, mode: str = 'chaining') -> float:
    if b2b_streak <= 1:
        return 0.0
    if mode in ('fixed', 'charging'):
        return 1.0
    if mode != 'chaining':
        raise ValueError(f'Unsupported B2B mode: {mode}')
    value = 1 + math.log1p((b2b_streak - 1) * .8)
    return math.floor(value) + (0 if b2b_streak == 2 else (value % 1) / 3)


def calculate_attack(lines_cleared: int, tspin_type: Optional[str] = None,
                     combo: int = 0, b2b_streak: int = 0,
                     is_perfect_clear: bool = False, combo_mode: str = 'multiplier',
                     b2b_mode: str = 'chaining', allclear_garbage: int = 10,
                     multiplier: float = 1.0, b2b_send: bool = True,
                     special_bonus: bool = False) -> int:
    if combo < 0:
        raise ValueError('combo must be nonnegative')
    damage = float(get_base_damage(lines_cleared, tspin_type))
    if lines_cleared and b2b_send:
        damage += get_b2b_bonus(b2b_streak, b2b_mode)
    if lines_cleared and combo:
        if combo_mode == 'multiplier':
            damage *= 1 + .25 * combo
            if combo >= 2:
                damage = max(damage, math.log1p(1.25 * combo))
        elif combo_mode in COMBO_TABLES:
            table = COMBO_TABLES[combo_mode]
            damage += table[min(combo - 1, len(table) - 1)]
        else:
            raise ValueError(f'Unsupported combo mode: {combo_mode}')
    attack = math.floor(damage * multiplier + 1e-9)
    if special_bonus:
        attack += 1
    if is_perfect_clear:
        attack += math.floor(allclear_garbage * multiplier)
    return attack


def update_b2b_and_combo(lines_cleared: int, tspin_type: Optional[str],
                         current_b2b: int, current_combo: int,
                         is_perfect_clear: bool = False, allclear_b2b: int = 0,
                         allclear_b2b_dupes: bool = True) -> Tuple[int, int]:
    if not lines_cleared:
        return current_b2b, -1
    addition = int(lines_cleared >= 4 or tspin_type in ('full', 'mini'))
    if is_perfect_clear:
        addition = addition + allclear_b2b if allclear_b2b_dupes else max(addition, allclear_b2b)
    return (current_b2b + addition if addition else 0), current_combo + 1
