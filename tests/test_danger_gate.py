"""Unit tests for Danger-Gated state-dependent KL scheduling."""
import torch
from rl_algo.danger_gate import compute_state_beta, extract_board_danger_stats


def test_danger_stats_and_beta_gate_behavior():
    # Batch of 4 boards:
    # 0: safe clean low stack (height=5, holes=0, incoming=0)
    # 1: high stack danger (height=15, holes=0, incoming=0)
    # 2: incoming garbage crisis (height=4, holes=0, incoming=8)
    # 3: hole crisis (height=6, holes=6, incoming=0)
    board = torch.zeros((4, 1, 40, 10), dtype=torch.float32)
    board[0, 0, :5, :9] = 1.0  # clean 5-high 9-wide stack
    board[1, 0, :18, :8] = 1.0  # 18-high danger stack (well above h0=14)
    board[2, 0, :4, :8] = 1.0  # low stack, heavy incoming
    board[3, 0, 5, :6] = 1.0  # roof at row 5 over 6 empty cols -> 5*6 = 30 holes (well > 10)

    incoming = torch.tensor([
        [0.0 / 40.0, 0.0],
        [0.0 / 40.0, 0.0],
        [8.0 / 40.0, 0.3],
        [0.0 / 40.0, 0.0],
    ], dtype=torch.float32)

    mh, holes, pend = extract_board_danger_stats(board, incoming)
    assert mh.tolist() == [5.0, 18.0, 4.0, 6.0]
    assert holes.tolist() == [0.0, 0.0, 0.0, 30.0]
    assert pend.tolist() == [0.0, 0.0, 8.0, 0.0]

    # Sigmoid gate
    beta_sig, stats_sig = compute_state_beta(board, incoming, beta_safe=0.50, beta_danger=0.01, mode="sigmoid")
    assert beta_sig[0].item() > 0.45, f"Safe state should keep high beta, got {beta_sig[0].item()}"
    assert beta_sig[1].item() < 0.08, f"High stack should relax beta, got {beta_sig[1].item()}"
    assert beta_sig[2].item() < 0.06, f"Heavy garbage should relax beta, got {beta_sig[2].item()}"
    assert beta_sig[3].item() < 0.03, f"Hole crisis should relax beta, got {beta_sig[3].item()}"

    # Hard threshold gate
    beta_hard, _ = compute_state_beta(board, incoming, beta_safe=0.50, beta_danger=0.01, mode="hard")
    torch.testing.assert_close(beta_hard, torch.tensor([0.50, 0.01, 0.01, 0.01]))
