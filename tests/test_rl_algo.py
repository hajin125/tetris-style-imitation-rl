"""Unit tests for SpatialActorCritic, exact variable-K KL divergence, and checkpoint export."""
import torch
from dataset import collate_tetris_batch
from inference import decision_sample, load_model, model_from_checkpoint
from playback import SoloGame
from rl_algo.actor_critic import (
    SpatialActorCritic,
    exact_categorical_kl,
    masked_log_prob_entropy,
)


def _sample_batch():
    g = SoloGame(None, seed=42, max_pieces=10)
    s1 = decision_sample({
        "board": g.board.grid, "current_piece": int(g.current),
        "hold_piece": int(g.held), "next_queue": [int(p) for p in g.bag.peek_next(5)],
        "combo": -1, "b2b": 0, "history": [], "can_clutch": False,
    })
    g.step()
    s2 = decision_sample({
        "board": g.board.grid, "current_piece": int(g.current),
        "hold_piece": int(g.held), "next_queue": [int(p) for p in g.bag.peek_next(5)],
        "combo": g.combo, "b2b": g.b2b, "history": list(g.history), "can_clutch": g.last_clear,
    })
    return collate_tetris_batch([s1, s2])


def test_actor_critic_parity_determinism_and_export():
    device = torch.device("cpu")
    ref = load_model("runs/stage2_bc/best.pt", device=device)
    ac = SpatialActorCritic.from_bc_checkpoint("runs/stage2_bc/best.pt", device=device)
    batch = _sample_batch()

    # Eval parity with BC checkpoint
    ref.eval()
    ac.eval()
    with torch.no_grad():
        out_ref = ref(**batch)
        out_ac = ac(**batch)
    torch.testing.assert_close(out_ac["logits"], out_ref["logits"], atol=1e-5, rtol=1e-5)
    assert out_ac["value"].shape == (2,)

    # Train-mode determinism (dropout=0 -> exact ratio == 1.0)
    ac.train()
    with torch.no_grad():
        out_train = ac(**batch)
    torch.testing.assert_close(out_train["logits"], out_ac["logits"], atol=1e-6, rtol=1e-6)

    # Export reloads natively via inference.model_from_checkpoint
    exported = ac.export_policy_checkpoint({"name": "test_export"}, {"update": 1, "val_top1": 0.68})
    reloaded = model_from_checkpoint(exported, device="cpu")
    with torch.no_grad():
        out_rel = reloaded(**batch)
    torch.testing.assert_close(out_rel["logits"], out_ref["logits"], atol=1e-5, rtol=1e-5)


def test_exact_kl_and_log_prob_mask_invariance():
    logits_p = torch.tensor([[2.0, 1.0, 0.0, 99.0], [0.5, -0.5, 50.0, -50.0]])
    logits_q = torch.tensor([[1.0, 1.5, -0.5, -99.0], [0.5, -0.5, -10.0, 10.0]])
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])

    kl_same = exact_categorical_kl(logits_p, logits_p, mask)
    torch.testing.assert_close(kl_same, torch.zeros(2), atol=1e-6, rtol=1e-6)

    kl_diff = exact_categorical_kl(logits_p, logits_q, mask)
    assert kl_diff[0].item() > 0.05
    assert abs(kl_diff[1].item()) < 1e-6

    acts = torch.tensor([0, 1])
    lp, ent = masked_log_prob_entropy(logits_p, mask, acts)
    assert torch.isfinite(lp).all() and (ent > 0).all()


def test_danger_gated_kl_penalty_weighting_and_gradients():
    from rl_algo.train_rl import compute_kl_penalty

    logits = torch.tensor([[2.0, 0.5, -0.5], [2.0, 0.5, -0.5]], requires_grad=True)
    ref_logits = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    mask = torch.ones((2, 3), dtype=torch.bool)

    # Row 0: safe clean low stack; Row 1: high-stack + heavy garbage crisis
    board = torch.zeros((2, 1, 40, 10), dtype=torch.float32)
    board[0, 0, :4, :9] = 1.0
    board[1, 0, :18, :8] = 1.0
    incoming = torch.tensor([[0.0, 0.0], [8.0 / 40.0, 0.5]], dtype=torch.float32)

    loss_dg, diag = compute_kl_penalty(
        logits, ref_logits, mask, board, incoming,
        gate_mode="sigmoid", beta_safe=0.50, beta_danger=0.01,
    )
    loss_dg.backward()
    grad_safe = logits.grad[0].abs().sum().item()
    grad_danger = logits.grad[1].abs().sum().item()

    # Identical KL on both rows -> safe row MUST receive >>10x stronger KL gradient than crisis row
    assert grad_safe > 15.0 * grad_danger, f"Expected safe grad >> danger grad, got {grad_safe} vs {grad_danger}"
    assert diag["danger_frac"] == 0.5
    assert diag["beta_eff"] > 0.20 and diag["beta_eff"] < 0.30

    # Uniform mode must give identical gradients to both rows
    logits_u = logits.detach().clone().requires_grad_(True)
    loss_u, _ = compute_kl_penalty(
        logits_u, ref_logits, mask, board, incoming,
        gate_mode="none", beta=0.08,
    )
    loss_u.backward()
    torch.testing.assert_close(logits_u.grad[0], logits_u.grad[1], atol=1e-6, rtol=1e-6)
