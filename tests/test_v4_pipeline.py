"""Unit tests for schema-v4 features, Zero-Init Residual Adapter parity, and v3/v4 interop."""
import numpy as np
import torch

from inference import load_model, model_from_checkpoint
from models.spatial_policy_v4 import SpatialPolicyV4
from rl_env.tetrio_1v1 import Tetrio1v1Env
from v4_features import V4_CAND_DIM, V4_CONTEXT_DIM, collate_v4_batch


def _collect_v4_obs_batch(n: int = 4):
    env = Tetrio1v1Env(max_pieces=80, agent_pps=3.5, opp_pps_range=(3.5, 3.5))
    obs, turn, _ = env.reset(seed=77, opp_kind="heuristic_aggro")
    samples = []
    # Play 20 steps so garbage, B2B, holes, and opponent stacks appear
    for step in range(25):
        if env.done:
            break
        if step in (0, 8, 16, 22):
            samples.append(obs)
        # Pick clean greedy action
        act = int(np.argmax(-obs["cand_features"][:, 5] - 5.0 * obs["cand_features"][:, 6]))
        obs, _, done, turn, _ = env.step_turn(act)
    assert len(samples) >= 2
    return collate_v4_batch(samples[:n])


def test_v4_zero_init_exact_epoch0_parity_with_v29():
    device = torch.device("cpu")
    v29 = load_model("runs/5han/v29/archive_pretrain_seed42/best.pt", device=device)
    v4_plain = SpatialPolicyV4.from_v3_checkpoint(
        "runs/5han/v29/archive_pretrain_seed42/best.pt", use_set_attn=False, dropout=0.0, device=device
    )
    v4_attn = SpatialPolicyV4.from_v3_checkpoint(
        "runs/5han/v29/archive_pretrain_seed42/best.pt", use_set_attn=True, dropout=0.0, device=device
    )
    v29.eval()
    v4_plain.eval()
    v4_attn.eval()

    batch = _collect_v4_obs_batch(4)
    assert batch["board_garbage"].shape == batch["board"].shape
    assert batch["board_garbage"].dtype == torch.float32
    assert batch["v4_context"].shape == (batch["board"].shape[0], V4_CONTEXT_DIM)
    assert batch["cand_v4_features"].shape[-1] == V4_CAND_DIM

    with torch.no_grad():
        # Existing v3 model must gracefully ignore extra v4 keys
        out_v29 = v29(**batch)
        out_v4 = v4_plain(**batch)
        out_v4a = v4_attn(**batch)

    torch.testing.assert_close(out_v4["logits"], out_v29["logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_v4a["logits"], out_v29["logits"], atol=1e-5, rtol=1e-5)


def test_v4_gradients_flow_and_checkpoint_roundtrip():
    device = torch.device("cpu")
    for use_attn in (False, True):
        model = SpatialPolicyV4.from_v3_checkpoint(
            "runs/5han/v29/archive_pretrain_seed42/best.pt", use_set_attn=use_attn, dropout=0.0, device=device
        )
        model.train()
        batch = _collect_v4_obs_batch(3)
        batch["target_idx"] = torch.zeros(batch["board"].shape[0], dtype=torch.long)
        out = model(**batch)
        out["loss"].backward()
        # Adapter weights must receive finite gradients
        assert model.garbage_stem.weight.grad is not None and torch.isfinite(model.garbage_stem.weight.grad).all()
        assert model.cand_adapter[-1].weight.grad is not None
        assert model.context_adapter[-1].weight.grad is not None
        if use_attn:
            assert model.set_attn.out_proj.weight.grad is not None

        # Round-trip save/load via inference.model_from_checkpoint
        ckpt = {
            "feature_schema": 4,
            "model_type": "v4",
            "model_args": model.base_model_args,
            "model_state": model.state_dict(),
            "config": {"name": f"test_v4_attn{int(use_attn)}"},
            "epoch": 1,
            "best_top1": 0.70,
        }
        reloaded = model_from_checkpoint(ckpt, device=device)
        model.eval()
        with torch.no_grad():
            o1 = model(**{k: v for k, v in batch.items() if k != "target_idx"})
            o2 = reloaded(**{k: v for k, v in batch.items() if k != "target_idx"})
        torch.testing.assert_close(o1["logits"], o2["logits"], atol=1e-6, rtol=1e-6)


def test_fast_board_garbage_cells_exact_parity():
    from engine.board import TetrisBoard
    from rl_env.fast_board import FastBoard, SEASON2_LEAGUE_RULES, fast_generate_decision_candidates

    tb = TetrisBoard()
    tb.push_garbage(3, 5)
    fb = FastBoard.from_grid(tb.grid)
    np.testing.assert_array_equal(fb.to_garbage_array()[0], (np.asarray(tb.grid) == 8).astype(np.uint8))

    # Drop an I-piece vertically into col 5 (filling the garbage hole, clearing 3 garbage rows)
    cands = fast_generate_decision_candidates(fb, 0, 7, [1, 2, 3, 4, 5], 0, -1, SEASON2_LEAGUE_RULES, can_hold=False)
    # Pick any move that clears lines and check parity with TetrisBoard
    clr = next((c for c in cands if c.lines_cleared > 0), cands[0])
    tb.lock_piece(clr.piece, clr.x, clr.y, clr.rot, clr.last_rotation, clr.last_kick, 0, -1, SEASON2_LEAGUE_RULES)
    fb.lock_candidate(clr)
    np.testing.assert_array_equal(fb.to_occupancy_array()[0], (np.asarray(tb.grid) != 0).astype(np.uint8))
    np.testing.assert_array_equal(fb.to_garbage_array()[0], (np.asarray(tb.grid) == 8).astype(np.uint8))


def test_actor_critic_v4_and_gail_discriminator():
    from rl_algo.actor_critic import SpatialActorCriticV4
    from rl_algo.gail_discriminator import (
        GAIL_WINDOW,
        ShortWindowStyleDiscriminator,
        extract_windows_from_seq,
        step_records_to_features,
        update_discriminator,
    )
    from rl_eval.style_metrics import aggregate_episode_xplus_style

    device = torch.device("cpu")
    v4 = SpatialPolicyV4.from_v3_checkpoint(
        "runs/5han/v29/archive_pretrain_seed42/best.pt", use_set_attn=True, dropout=0.0, device=device
    )
    ck = {
        "feature_schema": 4, "model_type": "v4", "model_args": v4.base_model_args,
        "model_state": v4.state_dict(), "config": {"name": "tmp"},
    }
    tmp_path = torch.hub.get_dir()
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "bc_v4.pt")
        torch.save(ck, p)
        ac = SpatialActorCriticV4.from_bc_checkpoint(p, device=device)
        batch = _collect_v4_obs_batch(2)
        out = ac(**batch)
        assert out["value"].shape == (2,)
        exported = ac.export_policy_checkpoint({"name": "exp_v4"}, {"update": 1, "val_top1": 0.70})
        reloaded = model_from_checkpoint(exported, device=device)
        with torch.no_grad():
            torch.testing.assert_close(reloaded(**batch)["logits"], out["logits"], atol=1e-5, rtol=1e-5)

    # Run a short heuristic episode and verify step_records -> X+ style + GAIL discriminator
    env = Tetrio1v1Env(max_pieces=40, agent_pps=3.5, opp_pps_range=(3.5, 3.5))
    obs, turn, info = env.reset(seed=101, opp_kind="heuristic_spike")
    while not env.done:
        act = int(np.argmax(-obs["cand_features"][:, 5] - 3.0 * obs["cand_features"][:, 6]))
        obs, _, done, turn, info = env.step_turn(act)
    recs = info["agent_telemetry"]["step_records"]
    assert len(recs) >= 15
    xp = aggregate_episode_xplus_style([info])
    assert xp["round_xplus_vectors"].shape == (1, 32)
    seq = step_records_to_features(recs)
    wins = extract_windows_from_seq(seq, window=GAIL_WINDOW)
    assert wins.shape[1:] == (GAIL_WINDOW, 12)
    disc = ShortWindowStyleDiscriminator()
    opt = torch.optim.AdamW(disc.parameters(), lr=1e-3)
    st = update_discriminator(disc, opt, wins, wins, device=device, steps=2, batch_size=8)
    assert "disc_loss" in st
    r_style = disc.style_reward(torch.from_numpy(wins[:4]), scale=0.015)
    assert r_style.shape == (4,) and r_style.abs().max().item() <= 0.0151

