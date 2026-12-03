import pytest
from engine import (PieceType as P, TetrisBoard, GameRules, TETROMINO_BLOCKS,
    generate_reachable_placements, generate_decision_candidates, match_candidate, try_rotation)
from engine.damage import calculate_attack, update_b2b_and_combo
from engine.rng import TetrIORNG, BagGenerator
from engine.srs_plus import is_valid_position


def test_rng_draw_count_and_known_bags():
    rng = TetrIORNG(1)
    rng.shuffle(range(7))
    reference = TetrIORNG(1)
    for _ in range(6): reference.next()
    assert rng.seed == reference.seed
    bag = BagGenerator(1)
    assert [p.name for p in bag.peek_next(21)] == ['O','J','I','L','S','T','Z','T','O','L','J','S','I','Z','L','I','S','O','T','Z','J']
    rotated = BagGenerator(1, no_szo=True)
    assert [p.name for p in rotated.peek_next(7)] == ['J','I','L','S','T','Z','O']
    assert len(set(bag.peek_next(7))) == 7


@pytest.mark.parametrize('x,y,rot', [(-3, 0, 0), (3,-3,0), (3,39,0), (3,10,0)])
def test_illegal_locks_do_not_mutate(x,y,rot):
    board = TetrisBoard()
    before = board.clone().grid
    with pytest.raises(ValueError): board.lock_piece(P.T,x,y,rot)
    assert board.grid == before


def test_collision_and_garbage_topout_are_explicit():
    board = TetrisBoard()
    board.lock_piece(P.O,4,0,0)
    before = board.clone().grid
    with pytest.raises(ValueError): board.lock_piece(P.O,4,0,0)
    assert board.grid == before
    board.grid[39][0] = 1
    with pytest.raises(OverflowError): board.push_garbage(1,4)
    assert board.grid[39][0] == 1
    with pytest.raises(ValueError): board.push_garbage(1,10)


def test_i_shape_and_floor_kick():
    assert set(TETROMINO_BLOCKS[P.I][0]) == {(0,2),(1,2),(2,2),(3,2)}
    board = TetrisBoard()
    assert is_valid_position(P.I,0,3,-2,board.grid)
    rotated = try_rotation(P.I,0,1,3,-2,board.grid)
    assert rotated == (4,0,4)
    assert is_valid_position(P.I,1,*rotated[:2],board.grid)


def test_replay_rule_attack_math():
    assert calculate_attack(4, combo=2, b2b_streak=2, b2b_mode='charging') == 7
    assert calculate_attack(2, 'full', is_perfect_clear=True, allclear_garbage=5) == 9
    assert calculate_attack(1, 'mini', b2b_streak=2, b2b_mode='charging') == 1
    assert update_b2b_and_combo(1,'mini',3,-1) == (4,0)
    assert update_b2b_and_combo(0,None,3,2) == (3,-1)
    assert update_b2b_and_combo(4,None,3,-1,True,1,False) == (4,0)
    board = TetrisBoard()
    board.grid[0] = [1]*10
    board.grid[0][4] = board.grid[0][5] = 0
    result = board.lock_piece(P.O,4,0,0,current_b2b=8,
        rules=GameRules(b2b_mode='charging',b2bcharge_base=3))
    assert result['surge_attack'] == 7


def tsd_board():
    board = TetrisBoard()
    board.grid[0] = [1 if x!=3 else 0 for x in range(10)]
    board.grid[1] = [1 if x not in (2,3,4) else 0 for x in range(10)]
    board.grid[2][2] = 1
    return board


def test_candidate_exact_y_hold_and_signed_height_changes():
    board = tsd_board()
    candidates = generate_decision_candidates(board,P.T,P.I,[P.O]*5)
    target = match_candidate(candidates,P.T,2,2,0,False,'full')
    assert target is not None
    c = candidates[target]
    assert c.lines_cleared == 2 and c.attack_sent == 4
    assert min(c.col_deltas) < 0
    assert any(c.piece == P.I and c.hold_used for c in candidates)
    assert any(c.piece == P.T and not c.hold_used for c in candidates)
    assert match_candidate(candidates,P.T,2,2,2,False,'full') is None
    assert any(c.x==2 and c.rot==2 and c.y==2 for c in candidates)
    empty_hold = generate_decision_candidates(TetrisBoard(),P.T,P.NONE,[P.I]*5)
    assert any(c.piece==P.I and c.hold_used for c in empty_hold)


def test_bfs_retains_rotation_metadata_for_spin_paths():
    board = TetrisBoard()
    rows = [[1,1,1,1,0,1,1,0,1,0],[1,0,0,1,1,0,0,0,1,0],
        [1,0,0,1,1,1,0,0,1,0],[0,0,0,1,0,1,0,0,1,0],
        [1,0,0,1,0,1,0,0,1,0],[0,0,0,1,0,0,0,0,0,0],[0]*10]
    board.grid[:7] = rows
    candidates = generate_reachable_placements(board,P.T)
    assert any((c.x,c.y,c.rot,c.tspin_type)==(6,0,3,'mini') for c in candidates)


def test_every_macro_path_reproduces_legal_transition():
    board = tsd_board()
    for c in generate_reachable_placements(board,P.T):
        x,y,rot = 3,20,0
        last_rotation = False
        kick = 0
        for action in c.path:
            if action=='down': y-=1;last_rotation=False;kick=0
            elif action in ('moveLeft','moveRight'):
                x += -1 if action=='moveLeft' else 1
                last_rotation=False;kick=0
            elif action.startswith('rotate'):
                nr=(rot+{'rotateCW':1,'rotateCCW':3,'rotate180':2}[action])%4
                x,y,ki=try_rotation(P.T,rot,nr,x,y,board.grid)
                rot=nr;last_rotation=True;kick=4 if ki==4 else 0
            elif action=='hardDrop':
                while is_valid_position(P.T,rot,x,y-1,board.grid): y-=1
            assert is_valid_position(P.T,rot,x,y,board.grid)
        assert (x,y,rot)==(c.x,c.y,c.rot)
        result=board.clone().lock_piece(P.T,x,y,rot,last_rotation,kick)
        assert result['tspin_type']==c.tspin_type


def test_blocked_current_spawn_cannot_be_rescued_by_hold():
    from engine.simulator import ReplaySimulator
    board = TetrisBoard()
    board.grid[21][3] = 1
    assert generate_reachable_placements(board, P.O, hold_used=True)
    assert not generate_decision_candidates(board, P.I, P.O, [P.T] * 5)
    sim = ReplaySimulator({'options': {'g': 0}, 'events': []})
    sim.board = board.clone()
    sim.started = True
    sim.hold_piece = P.O
    sim.spawn(P.I)
    assert sim.topped_out


def test_clutch_spawn_uses_same_limit_in_simulator_and_candidates():
    from engine.srs_plus import spawn_position
    from engine.simulator import ReplaySimulator
    board = TetrisBoard()
    for y in range(21, 38):
        board.grid[y][3] = 1
    assert spawn_position(P.I, board.grid, can_clutch=True) == (3, 36)
    candidates = generate_reachable_placements(board, P.I, can_clutch=True)
    assert candidates
    sim = ReplaySimulator({'options': {'g': 0}, 'events': []})
    sim.board = board.clone()
    sim.last_was_clear = True
    sim.spawn(P.I)
    assert not sim.topped_out and sim.y_int == 36
