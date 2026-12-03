"""Parity and integration tests for fast bitboard engine, Season 2 1v1 env, and VecEnv."""
import random
import numpy as np
import pytest

from dataset import encode_sample
from engine.board import TetrisBoard
from engine.movegen import generate_decision_candidates
from engine.pieces import PieceType
from engine.rng import BagGenerator
from parser.tetrio_replay import PiecePlacementSample
from rl_env.fast_board import (
    SEASON2_LEAGUE_RULES,
    FastBoard,
    encode_fast_decision,
    fast_generate_decision_candidates,
)
from rl_env.tetrio_1v1 import Tetrio1v1Env


def _cand_key(c):
    return (int(c.piece), c.rot, c.x, c.y, c.hold_used, c.tspin_type)


def test_fast_movegen_exact_parity_across_random_and_garbage_boards():
    rng = random.Random(12345)
    rules = SEASON2_LEAGUE_RULES
    bag = BagGenerator(777)

    board = TetrisBoard()
    # Add diverse garbage and jagged stack heights to stress spins, overhangs, 180 kicks, holes
    for step in range(40):
        if step % 6 == 2:
            hole = rng.randrange(10)
            board.push_garbage(rng.randint(1, 3), hole)
        cur = bag.next_piece()
        held = PieceType(rng.randrange(8))
        nxt = bag.peek_next(5)
        b2b = rng.choice([0, 1, 4, 5, 8])
        combo = rng.choice([-1, 0, 1, 3])
        can_clutch = rng.choice([False, True])

        ref_cands = generate_decision_candidates(
            board, cur, held, nxt, b2b, combo, rules, can_hold=True, can_clutch=can_clutch
        )
        fb = FastBoard.from_grid(board.grid)
        fast_cands = fast_generate_decision_candidates(
            fb, int(cur), int(held), [int(p) for p in nxt], b2b, combo, rules,
            can_hold=True, can_clutch=can_clutch,
        )

        ref_map = {_cand_key(c): c for c in ref_cands}
        fast_map = {_cand_key(c): c for c in fast_cands}
        assert set(ref_map.keys()) == set(fast_map.keys()), f"Step {step}: candidate keys mismatch"

        for k, rc in ref_map.items():
            fc = fast_map[k]
            assert fc.lines_cleared == rc.lines_cleared
            assert fc.is_pc == rc.is_pc
            assert fc.total_attack == rc.attack_sent
            assert fc.next_b2b == rc.next_b2b
            assert fc.next_combo == rc.next_combo
            assert fc.board_height == rc.board_height
            assert fc.holes == rc.holes
            assert fc.bumpiness == rc.bumpiness
            assert list(fc.col_deltas) == rc.col_deltas
            assert fc.phys_x == rc.phys_x

        if not ref_cands:
            break
        chosen_ref = rng.choice(ref_cands)
        chosen_fast = fast_map[_cand_key(chosen_ref)]
        # Verify schema-v3 encoding matches dataset.encode_sample bit-for-bit on same ordering
        ordered_fast = [fast_map[_cand_key(c)] for c in ref_cands]
        opp_b = TetrisBoard()
        opp_b.push_garbage(2, 4)
        sample = PiecePlacementSample(
            board=board, current_piece=cur, hold_piece=held, next_queue=nxt,
            placed_piece=cur, rot=0, x=0, y=0, hold_used=False, lines_cleared=0,
            attack_sent=0, combo=combo, b2b=b2b, candidates=ref_cands,
            target_candidate_idx=None, opp_board=opp_b, incoming_garbage=5.0,
            garbage_timer=25.0, history=[(2, 1, 4, 2)], rules=rules, can_clutch=can_clutch,
        )
        enc_ref = encode_sample(sample)
        enc_fast = encode_fast_decision(
            fb, FastBoard.from_grid(opp_b.grid), int(cur), int(held), [int(p) for p in nxt],
            [(2, 1, 4, 2)], 5.0, 25.0, combo, b2b, ordered_fast,
        )
        for key, val in enc_fast.items():
            np.testing.assert_allclose(val, enc_ref[key], atol=1e-6, err_msg=f"Mismatch in {key}")

        # Advance both boards identically and assert resulting occupancy matches
        board.lock_piece(
            chosen_ref.piece, chosen_ref.x, chosen_ref.y, chosen_ref.rot,
            chosen_ref.last_rotation, chosen_ref.last_kick, b2b, combo, rules,
        )
        fb.lock_candidate(chosen_fast)
        np.testing.assert_array_equal(
            fb.to_occupancy_array()[0],
            (np.asarray(board.grid, dtype=np.uint8) != 0).astype(np.uint8),
        )


def test_tetrio_1v1_env_heuristic_match_and_telemetry():
    env = Tetrio1v1Env(max_pieces=120, agent_pps=3.5, opp_pps_range=(3.2, 3.6))
    obs, turn, info = env.reset(seed=42, opp_kind="heuristic_aggro")
    assert turn == 0 and obs is not None
    steps = 0
    total_rew = 0.0
    while not env.done:
        assert turn == 0
        # Simple greedy choice using encoded candidate features
        k = len(obs["cand_piece"])
        feat = obs["cand_features"]
        scores = 20.0 * feat[:, 4] - 400.0 * feat[:, 6] - 40.0 * feat[:, 5]
        act = int(np.argmax(scores))
        obs, rew, done, turn, info = env.step_turn(act)
        total_rew += rew
        steps += 1
        assert steps <= 125
    assert env.done
    assert "agent_telemetry" in info and "win" in info
    assert info["agent_telemetry"]["pieces"] == steps
    assert sum(info["agent_telemetry"]["well_counts"]) >= 0


def test_tetrio_1v1_env_dual_turn_neural_opponent():
    env = Tetrio1v1Env(max_pieces=60, agent_pps=3.5, opp_pps_range=(3.5, 3.5))
    obs, turn, info = env.reset(seed=99, opp_kind="base_bc")
    turns_seen = set()
    while not env.done:
        turns_seen.add(turn)
        act = int(np.argmax(-obs["cand_features"][:, 6] - obs["cand_features"][:, 5]))
        obs, rew, done, turn, info = env.step_turn(act)
    assert turns_seen == {0, 1}
    assert info["opp_kind"] == "base_bc"
