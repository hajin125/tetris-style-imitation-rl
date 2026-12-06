"""Unit tests for Stage 2 BC v4 (SpatialAfterstateV5, GPU afterstates, Hold-Aux loss)."""
import torch
from models.spatial_policy_v4 import SpatialPolicyV4
from models.spatial_policy_v5 import SpatialAfterstateV5, AFTER_TACTICAL_DIM
from finetune_bc_v4 import compute_multitask_losses


def _dummy_v4_batch(bsz=3, k=12):
    board = torch.zeros(bsz, 1, 40, 10)
    board_gb = torch.zeros(bsz, 1, 40, 10)
    # Row 0-1 garbage with hole at col 4
    board[:, 0, 0:2, :] = 1.0
    board[:, 0, 0:2, 4] = 0.0
    board_gb[:, 0, 0:2, :] = 1.0
    board_gb[:, 0, 0:2, 4] = 0.0
    cand_mask = torch.zeros(bsz, k, dtype=torch.bool)
    cand_mask[:, :8] = True
    cand_hold = torch.zeros(bsz, k, 1)
    cand_hold[:, 4:8, 0] = 1.0
    return {
        "board": board,
        "opp_board": torch.zeros(bsz, 1, 40, 10),
        "board_garbage": board_gb,
        "opp_board_garbage": torch.zeros(bsz, 1, 40, 10),
        "current_piece": torch.tensor([0, 5, 2][:bsz], dtype=torch.long),
        "hold_piece": torch.tensor([5, 7, 0][:bsz], dtype=torch.long),
        "next_queue": torch.tensor([[1, 2, 3, 4, 6]] * bsz, dtype=torch.long),
        "history": torch.full((bsz, 4, 4), 0, dtype=torch.long),
        "history_lengths": torch.zeros(bsz, dtype=torch.long),
        "incoming_garbage": torch.zeros(bsz, 2),
        "state_features": torch.zeros(bsz, 2),
        "v4_context": torch.zeros(bsz, 23),
        "cand_piece": torch.zeros(bsz, k, dtype=torch.long),
        "cand_rot": torch.zeros(bsz, k, dtype=torch.long),
        "cand_x": torch.arange(k).clamp(0, 6).unsqueeze(0).expand(bsz, -1).clone(),
        "cand_y": torch.full((bsz, k), 2.0),
        "cand_hold_used": cand_hold,
        "cand_features": torch.zeros(bsz, k, 8),
        "cand_col_deltas": torch.zeros(bsz, k, 10),
        "cand_v4_features": torch.zeros(bsz, k, 10),
        "cand_mask": cand_mask,
    }


def test_v5_zero_init_parity_with_v4():
    v4 = SpatialPolicyV4(channels=16, blocks=2, context_dim=32, hidden_dim=64, dropout=0.0).eval()
    v5 = SpatialAfterstateV5(channels=16, blocks=2, context_dim=32, hidden_dim=64, dropout=0.0, after_dim=32, set_d_model=48).eval()
    v5.load_state_dict(v4.state_dict(), strict=False)
    batch = _dummy_v4_batch()
    with torch.no_grad():
        l4 = v4(**batch)["logits"]
        l5 = v5(**batch)["logits"]
    diff = (l4 - l5).masked_select(batch["cand_mask"]).abs().max().item()
    assert diff < 1e-5, f"Expected exact zero-init parity, got {diff}"


def test_v5_gpu_afterstates_and_garbage_hole_detection():
    v5 = SpatialAfterstateV5(channels=16, blocks=2, context_dim=32, hidden_dim=64, dropout=0.0, after_dim=32, set_d_model=48).eval()
    batch = _dummy_v4_batch(bsz=2, k=6)
    batch["cand_mask"][:, :] = False
    batch["cand_mask"][:, :2] = True
    # Candidate 0: I piece flat at x=0, y=2 -> covers cols 0..3 (leaves garbage hole col 4 OPEN!)
    # Candidate 1: I piece flat at x=2, y=2 -> covers cols 2..5 (BURIES garbage hole col 4!)
    batch["cand_piece"][:, :] = 0  # I
    batch["cand_rot"][:, :] = 0
    batch["cand_x"][:, 0] = 0
    batch["cand_x"][:, 1] = 2
    batch["cand_y"][:, :] = 2.0
    rows, cands, grids, tac, ph, p0, p1, p2 = v5._compute_gpu_afterstates(
        batch["board"], batch["board_garbage"], batch["current_piece"], batch["hold_piece"],
        batch["next_queue"], batch["cand_piece"], batch["cand_rot"], batch["cand_x"],
        batch["cand_y"], batch["cand_hold_used"], batch["cand_mask"],
    )
    assert tac.shape[-1] == AFTER_TACTICAL_DIM
    assert grids.shape[1:] == (5, 24, 10)
    # Candidate 0 (idx 0 for board 0): blocking_gb (col idx 37) == 0.0, gb_hole_open (idx 39) == 1.0
    assert tac[0, 37].item() == 0.0
    assert tac[0, 39].item() == 1.0
    # Candidate 1 (idx 1 for board 0): blocking_gb > 0, gb_hole_open == 0.0
    assert tac[1, 37].item() > 0.0
    assert tac[1, 39].item() == 0.0


def test_multitask_hold_and_value_losses_backprop():
    v5 = SpatialAfterstateV5(channels=16, blocks=2, context_dim=32, hidden_dim=64, dropout=0.0, after_dim=32, set_d_model=48).train()
    batch = _dummy_v4_batch(bsz=3, k=10)
    target = torch.tensor([1, 5, 2], dtype=torch.long)
    weights = torch.ones(3)
    r_win = torch.tensor([1.0, -1.0, 0.0])
    out = v5(**batch)
    total, ce_l, kd_l, hold_l, val_l = compute_multitask_losses(
        out, batch, target, weights, r_win, hold_aux_weight=0.15, value_aux_weight=0.05
    )
    assert hold_l.item() > 0.0
    assert val_l.item() > 0.0
    total.backward()
    assert v5.after_transformer.out_proj.weight.grad is not None
    assert v5.after_transformer.out_proj.weight.grad.abs().sum().item() > 0.0


def test_actor_critic_v5_roundtrip_parity(tmp_path):
    from inference import model_from_checkpoint
    from rl_algo.actor_critic import load_actor_critic

    v5 = SpatialAfterstateV5(
        channels=16, blocks=2, context_dim=32, hidden_dim=64, dropout=0.0, after_dim=32, set_d_model=48
    ).eval()
    ck_path = tmp_path / "bc_v4_test.pt"
    torch.save(
        {
            "feature_schema": 4,
            "model_type": "v5_hybrid",
            "model_args": v5.base_model_args,
            "model_state": v5.state_dict(),
            "config": {"player": "5han", "model_type": "v5_hybrid"},
        },
        ck_path,
    )
    ac = load_actor_critic(str(ck_path), device=torch.device("cpu")).eval()
    batch = _dummy_v4_batch(bsz=3, k=10)
    with torch.no_grad():
        l_bc = v5(**batch)["logits"]
        out_ac = ac(**batch)
    diff = (l_bc - out_ac["logits"]).masked_select(batch["cand_mask"]).abs().max().item()
    assert diff < 1e-5
    assert out_ac["value"].shape == (3,)

    exported = ac.export_policy_checkpoint({"name": "smoke"}, {"update": 1, "val_top1": 0.7})
    reloaded = model_from_checkpoint(exported, device="cpu")
    with torch.no_grad():
        l_re = reloaded(**batch)["logits"]
    assert (l_bc - l_re).masked_select(batch["cand_mask"]).abs().max().item() < 1e-5
