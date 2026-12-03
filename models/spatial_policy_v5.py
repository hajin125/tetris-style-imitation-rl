"""Schema-v4 Hybrid Spatial + Post-Placement Afterstate CNN + Cross-Candidate Set-Transformer (v5_hybrid).

Directly addresses the two root causes limiting pure BC imitation of 5han:
  1. Post-Placement Blindness: Reconstructs exact post-clear occupancy, garbage blocks, holes,
     cavities/overhangs, and garbage-hole burial depth on GPU for every legal candidate, encoded
     through a FiLM-conditioned Afterstate CNN conditioned on the EXACT post-move piece horizon
     (post_hold, post_next_0, post_next_1, post_next_2).
  2. Hold-vs-No-Hold Mismatch (56.8% of BC v3 errors): Performs explicit Hold-Group cross-pooling
     and 2-layer Cross-Candidate Self-Attention over all legal candidates simultaneously so non-hold
     and hold options directly compete with full afterstate + future-queue context.

100% compatible with:
  - Zero-Init Residual loading from pretrained v29 (v3) OR Stage 2 BC v3 (v4) checkpoints
  - Standalone wider/deeper training from scratch (e.g., 64ch x 6blk) on universal X+ replays
  - Live 1v1 evaluation, web_server, render_comparison_gif, and Stage 3 RL (ActorCritic).
"""
from typing import Optional, Tuple
import torch
from torch import nn
import torch.nn.functional as F

from engine.pieces import PieceType
from models.spatial_policy_v4 import SpatialPolicyV4, V4_CAND_DIM, V4_CONTEXT_DIM

PIECE_I_IDX = int(PieceType.I)
PIECE_T_IDX = int(PieceType.T)
AFTER_TACTICAL_DIM = 52


class AfterstateBoardEncoder(nn.Module):
    """rocBLAS-native Tri-Branch FiLM Afterstate Encoder over [N, 5, 24, 10] -> [N, out_dim].

    Combines three complementary inductive biases with 0 MIOpen Conv2d overhead (~3 ms/batch in bf16):
      - Branch A (Global 24x10): exact position-aware well & opener geometry across all 1,200 cells.
      - Branch B (Column-equivariant): shared vertical MLP across all 10 columns (heights, hole burial, garbage hole).
      - Branch C (Row-equivariant): shared horizontal MLP across all 24 rows (T-spin overhangs, near-full rows).
    Conditioned via FiLM on the exact post-move piece horizon (post_hold, post_next_0..2, cand_v4).
    """

    def __init__(self, cond_dim: int, out_dim: int = 96, dropout: float = 0.1):
        super().__init__()
        self.global_fc = nn.Linear(5 * 24 * 10, 192)
        self.col_net = nn.Sequential(nn.Linear(5 * 24, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.row_net = nn.Sequential(nn.Linear(5 * 10, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU())
        fuse_dim = 192 + 10 * 24 + 24 * 16  # 816
        self.norm1 = nn.LayerNorm(fuse_dim)
        self.proj1 = nn.Linear(fuse_dim, 192)
        self.norm2 = nn.LayerNorm(192)
        self.film = nn.Linear(cond_dim, 192 * 2)
        self.proj2 = nn.Sequential(
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(192, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, grids: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        n = grids.shape[0]
        g = F.silu(self.global_fc(grids.reshape(n, -1)))
        col = self.col_net(grids.permute(0, 3, 1, 2).reshape(n, 10, 120)).reshape(n, 240)
        row = self.row_net(grids.permute(0, 2, 1, 3).reshape(n, 24, 50)).reshape(n, 384)
        h = self.proj1(self.norm1(torch.cat([g, col, row], dim=-1)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = F.silu(self.norm2(h) * (1.0 + scale) + shift)
        return self.proj2(h)


class CrossCandidateBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + SwiGLU-style FFN over legal candidates."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=~cand_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class CrossCandidateSetTransformer(nn.Module):
    """2-layer Cross-Candidate Set-Transformer with explicit Hold-vs-No-Hold group comparison."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 160,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Explicit Hold-group cross-comparison fusion (self-group max + opp-group max + opp-group mean)
        self.hold_fuse = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([CrossCandidateBlock(d_model, num_heads, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, 1)
        # Zero-init residual head so Epoch 0 preserves pretrained logits identically
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _masked_max_mean(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        has_any = mask.any(dim=1, keepdim=True)  # [B, 1]
        m_f = mask.unsqueeze(-1).float()
        cnt = m_f.sum(dim=1).clamp_min(1.0)
        mean_v = (x * m_f).sum(dim=1) / cnt
        max_v = x.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        max_v = torch.where(has_any, max_v, torch.zeros_like(max_v))
        return max_v, mean_v

    def forward(self, cand_repr: torch.Tensor, cand_mask: torch.Tensor, hold_used: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(cand_repr)
        is_hold = hold_used[..., 0] >= 0.5
        m0 = cand_mask & (~is_hold)
        m1 = cand_mask & is_hold
        max0, mean0 = self._masked_max_mean(x, m0)
        max1, mean1 = self._masked_max_mean(x, m1)

        k = x.shape[1]
        is_h_exp = is_hold.unsqueeze(-1)
        self_max = torch.where(is_h_exp, max1[:, None].expand(-1, k, -1), max0[:, None].expand(-1, k, -1))
        opp_max = torch.where(is_h_exp, max0[:, None].expand(-1, k, -1), max1[:, None].expand(-1, k, -1))
        opp_mean = torch.where(is_h_exp, mean0[:, None].expand(-1, k, -1), mean1[:, None].expand(-1, k, -1))
        x = x + self.hold_fuse(torch.cat([x, self_max, opp_max, opp_mean], dim=-1))

        for layer in self.layers:
            x = layer(x, cand_mask)
        return self.out_proj(self.final_norm(x)).squeeze(-1)


class SpatialAfterstateV5(SpatialPolicyV4):
    """Hybrid Spatial + FiLM Post-Placement Afterstate CNN + 2-Layer Hold-Aware Set-Transformer."""

    feature_schema = 4

    def __init__(
        self,
        channels: int = 48,
        blocks: int = 4,
        context_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.12,
        label_smoothing: float = 0.0,
        v4_context_dim: int = V4_CONTEXT_DIM,
        v4_cand_dim: int = V4_CAND_DIM,
        after_dim: int = 96,
        set_d_model: int = 160,
        set_layers: int = 2,
        set_heads: int = 4,
        use_set_attn: bool = False,  # kept False so parent legacy set_attn is off; replaced by afterstate_transformer
    ):
        super().__init__(
            channels=channels,
            blocks=blocks,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            label_smoothing=label_smoothing,
            v4_context_dim=v4_context_dim,
            v4_cand_dim=v4_cand_dim,
            use_set_attn=False,
        )
        self.after_dim = after_dim
        self.set_d_model = set_d_model
        self.set_layers = set_layers
        self.set_heads = set_heads

        # FiLM conditioning for Afterstate CNN: post_hold(16) + post_next0..2(48) + cand_feat(8) + cand_v4(10) = 82
        after_cond_dim = 16 * 4 + 8 + v4_cand_dim
        self.after_cnn = AfterstateBoardEncoder(cond_dim=after_cond_dim, out_dim=after_dim, dropout=dropout)

        # Full candidate representation fed to Hold-Aware 2-Layer Cross-Candidate Set-Transformer:
        # base_logit(1) + rel_logit(1) + base_prob(1) + base_pair_hidden(hidden_dim) +
        # after_cnn(after_dim) + after_tactical(52) + post_piece_embs(64) +
        # cand_v4(10) + cand_features(8) + cand_hold_used(1) + v4_context(23)
        trans_in = 3 + hidden_dim + after_dim + AFTER_TACTICAL_DIM + 64 + v4_cand_dim + 8 + 1 + v4_context_dim
        self.after_transformer = CrossCandidateSetTransformer(
            in_dim=trans_in,
            d_model=set_d_model,
            num_layers=set_layers,
            num_heads=set_heads,
            dropout=dropout,
        )

        # Auxiliary round-win value head (trained multi-task during BC; zero inference cost)
        self.aux_value_head = nn.Sequential(
            nn.Linear(context_dim * 2 + v4_context_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        self.base_model_args = {
            "channels": channels,
            "blocks": blocks,
            "context_dim": context_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "label_smoothing": label_smoothing,
            "v4_context_dim": v4_context_dim,
            "v4_cand_dim": v4_cand_dim,
            "after_dim": after_dim,
            "set_d_model": set_d_model,
            "set_layers": set_layers,
            "set_heads": set_heads,
        }

    def v5_new_parameters(self):
        """Parameters belonging strictly to v5 afterstate CNN, set-transformer, and aux value head."""
        for m in (self.after_cnn, self.after_transformer, self.aux_value_head):
            yield from m.parameters()

    def v4_adapter_parameters(self):
        """All adapter/new parameters beyond the v3 SpatialPolicy backbone."""
        yield from super().v4_adapter_parameters()
        yield from self.v5_new_parameters()

    def _compute_gpu_afterstates(
        self,
        board: torch.Tensor,
        board_garbage: torch.Tensor,
        current_piece: torch.Tensor,
        hold_piece: torch.Tensor,
        next_queue: torch.Tensor,
        cand_piece: torch.Tensor,
        cand_rot: torch.Tensor,
        cand_x: torch.Tensor,
        cand_y: torch.Tensor,
        cand_hold_used: torch.Tensor,
        cand_mask: torch.Tensor,
    ):
        """Reconstruct exact post-clear board, garbage mask, holes, cavities, and tactical features on GPU."""
        device = board.device
        rows, cands = cand_mask.nonzero(as_tuple=True)
        n_val = rows.numel()

        # Pre-placement garbage-hole burial count per board [B] for exact delta
        rn = torch.arange(1, 41, device=device, dtype=torch.float32)[None, :, None]  # [1, 40, 1]
        r_idx = torch.arange(40, device=device)
        b_occ = board[:, 0] > 0.5
        b_gb = board_garbage[:, 0] > 0.5
        b_gb_any = b_gb.any(dim=2)
        b_top_gb_y = (b_gb_any.float() * rn.squeeze(-1)).amax(dim=1).long() - 1
        b_has_gb = b_top_gb_y >= 0
        b_top_gb_row = b_gb.gather(1, b_top_gb_y.clamp_min(0)[:, None, None].expand(-1, 1, 10)).squeeze(1)
        b_gb_hole = (~b_top_gb_row) & b_has_gb[:, None]
        b_above = (r_idx[None, :] > b_top_gb_y[:, None])[:, :, None]
        b_blocking = (b_occ & b_above & b_gb_hole[:, None, :]).float().sum(dim=(1, 2))  # [B]

        before_occ = b_occ[rows]  # [N, 40, 10]
        before_gb = b_gb[rows]    # [N, 40, 10]

        shape = self.geometry[cand_piece[rows, cands].clamp(0, 6), cand_rot[rows, cands]]
        px = (cand_x[rows, cands, None] + shape[..., 0]).clamp(0, 9)
        py = (cand_y[rows, cands, None].long() + shape[..., 1]).clamp(0, 39)

        occ = before_occ.flatten(1).clone()
        occ.scatter_(1, py * 10 + px, True)
        occ = occ.view(n_val, 40, 10)

        full = occ.all(dim=-1)  # [N, 40]
        row_grid = r_idx[None].expand(n_val, -1)
        order = (row_grid + full.long() * 40).argsort(dim=-1, stable=True)
        keep = row_grid < (40 - full.sum(dim=-1))[:, None]
        order_exp = order[:, :, None].expand(-1, -1, 10)
        keep_exp = keep[:, :, None]

        after_occ = occ.gather(1, order_exp) & keep_exp
        after_gb = before_gb.gather(1, order_exp) & keep_exp

        after_holes = (after_occ.flip(1).cumsum(1).flip(1) > 0) & (~after_occ)
        diff_map = after_occ != before_occ

        left_f = F.pad(after_occ[:, :, :-1], (1, 0), value=True)
        right_f = F.pad(after_occ[:, :, 1:], (0, 1), value=True)
        above_f = F.pad(after_occ[:, 1:, :], (0, 0, 0, 1), value=False)
        overhang_map = (~after_occ) & above_f & (left_f | right_f)
        well_map = (~after_occ) & left_f & right_f & (~after_holes)
        cavity_map = overhang_map | well_map

        # 5-channel [N, 5, 24, 10] spatial tensor
        grids = torch.stack(
            [
                after_occ[:, :24, :],
                after_gb[:, :24, :],
                after_holes[:, :24, :],
                diff_map[:, :24, :],
                cavity_map[:, :24, :],
            ],
            dim=1,
        ).float()

        # Exact 52-dim post-placement tactical & garbage-hole features
        col_h = (after_occ.float() * rn).amax(dim=1)  # [N, 10]
        col_diffs = col_h[:, 1:] - col_h[:, :-1]      # [N, 9]
        col_holes = after_holes.float().sum(dim=1)    # [N, 10]
        max_h = col_h.amax(dim=1) / 24.0
        min_h = col_h.amin(dim=1) / 24.0
        mean_h = col_h.mean(dim=1) / 24.0
        bump = col_diffs.abs().sum(dim=1) / 40.0
        tot_holes = col_holes.sum(dim=1) / 20.0
        has_hole_below = after_holes.cumsum(dim=1) > 0
        buried = (after_occ & has_hole_below).float().sum(dim=(1, 2)) / 30.0

        # Exact garbage-hole access after placement
        gb_any = after_gb.any(dim=2)
        gb_rows = gb_any.float().sum(dim=1)
        top_gb_y = (gb_any.float() * rn.squeeze(-1)).amax(dim=1).long() - 1
        has_gb = top_gb_y >= 0
        top_gb_row = after_gb.gather(1, top_gb_y.clamp_min(0)[:, None, None].expand(-1, 1, 10)).squeeze(1)
        gb_hole = (~top_gb_row) & has_gb[:, None]
        above_gb = (r_idx[None, :] > top_gb_y[:, None])[:, :, None]
        blocking_gb = (after_occ & above_gb & gb_hole[:, None, :]).float().sum(dim=(1, 2))
        delta_blocking_gb = (blocking_gb - b_blocking[rows]).clamp(-10.0, 10.0) / 10.0
        gb_hole_open = (has_gb & (blocking_gb < 0.5)).float()

        overhang_cnt = overhang_map.float().sum(dim=(1, 2)) / 10.0
        well_cells = well_map.float().sum(dim=(1, 2)) / 20.0
        well_col_norm = col_h.argmin(dim=1).float() / 9.0
        well_depth = (col_h.kthvalue(2, dim=1).values - col_h.amin(dim=1)) / 10.0
        overflow_24 = after_occ[:, 24:, :].float().sum(dim=(1, 2)) / 20.0
        row_trans = (after_occ[:, :24, 1:] != after_occ[:, :24, :-1]).float().sum(dim=(1, 2)) / 40.0

        # Exact post-move piece horizon (Hold-vs-No-Hold killer!)
        hu = cand_hold_used[rows, cands, 0] > 0.5
        cur_p = current_piece[rows]
        hld_p = hold_piece[rows]
        nq = next_queue[rows]
        hold_empty = hld_p == 7
        shift = hu & hold_empty

        post_hold = torch.where(hu, cur_p, hld_p).clamp(0, 7)
        post_next0 = torch.where(shift, nq[:, 1], nq[:, 0]).clamp(0, 7)
        post_next1 = torch.where(shift, nq[:, 2], nq[:, 1]).clamp(0, 7)
        post_next2 = torch.where(shift, nq[:, 3], nq[:, 2]).clamp(0, 7)

        # 10+9+10 + 6 + 5 + 6 + 6 = 52 exact scalar features
        tactical = torch.cat(
            [
                col_h / 24.0,                    # 10
                col_diffs / 10.0,                # 9
                col_holes / 10.0,                # 10
                torch.stack(
                    [
                        max_h, min_h, mean_h, bump, tot_holes, buried,  # 6
                        top_gb_y.clamp_min(0).float() / 20.0,           # 1
                        gb_rows / 20.0,                                 # 1
                        blocking_gb.clamp(0.0, 20.0) / 10.0,            # 1
                        delta_blocking_gb,                              # 1
                        gb_hole_open,                                   # 1 -> 5
                        overhang_cnt, well_cells, well_col_norm,        # 3
                        well_depth, overflow_24, row_trans,             # 3 -> 6
                        (post_hold == PIECE_T_IDX).float(),             # 1
                        (post_hold == PIECE_I_IDX).float(),             # 1
                        (post_next0 == PIECE_T_IDX).float(),            # 1
                        (post_next0 == PIECE_I_IDX).float(),            # 1
                        hold_empty.float(),                             # 1
                        (post_hold != hld_p).float(),                   # 1 -> 6
                    ],
                    dim=-1,
                ),
            ],
            dim=-1,
        )
        return rows, cands, grids, tactical, post_hold, post_next0, post_next1, post_next2

    def forward(
        self,
        board,
        opp_board,
        current_piece,
        hold_piece,
        next_queue,
        history,
        history_lengths,
        incoming_garbage,
        state_features,
        cand_piece,
        cand_rot,
        cand_x,
        cand_y,
        cand_hold_used,
        cand_features,
        cand_col_deltas,
        cand_mask,
        target_idx=None,
        board_garbage=None,
        opp_board_garbage=None,
        v4_context=None,
        cand_v4_features=None,
        context_delta=None,
        field_delta=None,
        candidate_delta=None,
        **_extra,
    ):
        b, k = cand_piece.shape
        device = board.device

        if board_garbage is None:
            board_garbage = torch.zeros_like(board)
        if opp_board_garbage is None:
            opp_board_garbage = torch.zeros_like(opp_board)
        if v4_context is None:
            v4_context = torch.zeros((b, self.v4_context_dim), device=device, dtype=board.dtype)
        if cand_v4_features is None:
            cand_v4_features = torch.zeros((b, k, self.v4_cand_dim), device=device, dtype=board.dtype)

        # Residual 1 & 2 (v4 garbage stem + v4 context adapter)
        gb_delta = self.garbage_stem(torch.cat([board_garbage, opp_board_garbage], dim=1))
        total_field_delta = gb_delta if field_delta is None else (field_delta + gb_delta)
        ctx_delta = self.context_adapter(v4_context)
        total_ctx_delta = ctx_delta if context_delta is None else (context_delta + ctx_delta)

        # Pretrained spatial backbone
        history_mask = torch.arange(history.shape[1], device=device)[None] < history_lengths[:, None]
        hist_emb = self.piece_emb(history[:, :, 0]) * history_mask[:, :, None]
        hist_attributes = torch.cat(
            [
                F.one_hot(history[:, :, 1], 4),
                F.one_hot(history[:, :, 2], 10),
                F.one_hot(history[:, :, 3], 5),
            ],
            -1,
        ).float() * history_mask[:, :, None]
        row_numbers = torch.arange(1, 41, device=device)[None, :, None]
        opp_heights = (opp_board[:, 0] * row_numbers).amax(1) / 40
        context = self.context(
            torch.cat(
                [
                    self.piece_emb(current_piece),
                    self.piece_emb(hold_piece),
                    self.piece_emb(next_queue).flatten(1),
                    hist_emb.flatten(1),
                    hist_attributes.flatten(1),
                    incoming_garbage,
                    state_features,
                    opp_heights,
                    opp_board[:, 0].mean(1),
                ],
                -1,
            )
        )
        context = context + total_ctx_delta

        field = self.stem(torch.cat([board, opp_board, self.coordinates.expand(b, -1, -1, -1)], 1))
        field = field + total_field_delta
        for block in self.blocks:
            field = block(field, context)
        global_field = self.global_field(field)

        # Base candidate spatial + MLP scoring (capture penultimate hidden state for Set-Transformer!)
        geometry = self.geometry[cand_piece.clamp(0, 6), cand_rot]
        x = cand_x[:, :, None] + geometry[..., 0]
        y = cand_y.long()[:, :, None] + geometry[..., 1]
        index = y.clamp(0, 39) * 10 + x.clamp(0, 9)
        local = field.flatten(2).gather(2, index.flatten(1)[:, None].expand(-1, field.shape[1], -1))
        local = local.view(b, field.shape[1], k, 4).permute(0, 2, 3, 1).flatten(2)
        features = torch.cat(
            [
                local,
                context[:, None].expand(-1, k, -1),
                global_field[:, None].expand(-1, k, -1),
                self.piece_emb(cand_piece),
                F.one_hot(cand_rot, 4),
                F.one_hot(cand_x.clamp(0, 9), 10),
                cand_hold_used,
                cand_features,
                cand_col_deltas,
                cand_y[:, :, None] / 40,
            ],
            -1,
        )
        # Extract penultimate hidden state of self.score (all layers except final Linear(hidden_dim, 1))
        pair_hidden = features
        for layer in self.score[:-1]:
            pair_hidden = layer(pair_hidden)
        pair_scores = self.score[-1](pair_hidden).squeeze(-1)

        spatial = self.spatial_head(field).flatten(2)
        anchor = y.amin(-1).clamp(0, 39) * 10 + cand_x.clamp(0, 9)
        action_channel = cand_piece.clamp(0, 6) * 4 + cand_rot
        spatial_scores = spatial.flatten(1).gather(1, action_channel * 400 + anchor)
        base_logits = pair_scores + spatial_scores

        ctx_exp = context[:, None].expand(-1, k, -1)
        v4_ctx_exp = v4_context[:, None].expand(-1, k, -1)
        cand_delta = self.cand_adapter(torch.cat([cand_v4_features, ctx_exp, v4_ctx_exp], dim=-1)).squeeze(-1)
        v4_logits = base_logits + cand_delta

        # --- NEW v5: GPU Post-Placement Afterstate CNN + Hold-Aware 2-Layer Set-Transformer ---
        rows, cands, grids, tactical, p_hold, p_n0, p_n1, p_n2 = self._compute_gpu_afterstates(
            board, board_garbage, current_piece, hold_piece, next_queue,
            cand_piece, cand_rot, cand_x, cand_y, cand_hold_used, cand_mask,
        )
        post_piece_emb = torch.cat(
            [self.piece_emb(p_hold), self.piece_emb(p_n0), self.piece_emb(p_n1), self.piece_emb(p_n2)],
            dim=-1,
        )  # [N, 64]
        after_cond = torch.cat(
            [post_piece_emb, cand_features[rows, cands], cand_v4_features[rows, cands]],
            dim=-1,
        )  # [N, 82]
        after_emb_flat = self.after_cnn(grids, after_cond)  # [N, after_dim]

        # Scatter packed valid candidate features cleanly back into [B, K, D]
        after_emb = after_emb_flat.new_zeros((b, k, self.after_dim))
        after_emb[rows, cands] = after_emb_flat
        after_tac = tactical.new_zeros((b, k, AFTER_TACTICAL_DIM))
        after_tac[rows, cands] = tactical
        post_p_grid = post_piece_emb.new_zeros((b, k, 64))
        post_p_grid[rows, cands] = post_piece_emb

        masked_v4 = v4_logits.masked_fill(~cand_mask, -1e9)
        rel_logit = ((v4_logits - masked_v4.amax(dim=-1, keepdim=True)).clamp(-15.0, 0.0) / 5.0)
        base_prob = F.softmax(masked_v4, dim=-1)

        trans_in = torch.cat(
            [
                (v4_logits.clamp(-20.0, 20.0) / 5.0).unsqueeze(-1),
                rel_logit.unsqueeze(-1),
                base_prob.unsqueeze(-1),
                pair_hidden,
                after_emb,
                after_tac,
                post_p_grid,
                cand_v4_features,
                cand_features,
                cand_hold_used,
                v4_ctx_exp,
            ],
            dim=-1,
        )
        v5_delta = self.after_transformer(trans_in, cand_mask, cand_hold_used)
        logits = v4_logits + v5_delta
        if candidate_delta is not None:
            logits = logits + candidate_delta

        out = self.finish_policy(
            logits, cand_mask, target_idx, features, context, global_field, cand_hold_used, cand_x
        )
        out["aux_value_logit"] = self.aux_value_head(torch.cat([global_field, context, v4_context], dim=-1)).squeeze(-1)
        return out

    @classmethod
    def from_pretrained_checkpoint(
        cls,
        ckpt_path: str,
        *,
        dropout: Optional[float] = None,
        after_dim: Optional[int] = None,
        set_d_model: Optional[int] = None,
        set_layers: Optional[int] = None,
        set_heads: Optional[int] = None,
        device: str = "cpu",
    ) -> "SpatialAfterstateV5":
        """Initialize SpatialAfterstateV5 from v3 (v29), v4 (stage2_bc_v3), OR v5_hybrid (Stage 1 pretrain)."""
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        margs = dict(ck.get("model_args", {}))
        margs.pop("use_set_attn", None)
        margs.pop("set_attn_dim", None)
        margs.pop("set_attn_heads", None)
        if dropout is not None:
            margs["dropout"] = dropout
        if after_dim is not None:
            margs["after_dim"] = after_dim
        if set_d_model is not None:
            margs["set_d_model"] = set_d_model
        if set_layers is not None:
            margs["set_layers"] = set_layers
        if set_heads is not None:
            margs["set_heads"] = set_heads
        model = cls(**margs).to(device)
        # Filter out legacy set_attn keys if loading from a v4_setattn ckpt
        state = {k: v for k, v in ck["model_state"].items() if not k.startswith("set_attn.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        allowed_prefixes = (
            "garbage_stem.",
            "context_adapter.",
            "cand_adapter.",
            "after_cnn.",
            "after_transformer.",
            "aux_value_head.",
        )
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(f"Unexpected checkpoint->v5 mismatch: missing={bad_missing}, unexpected={unexpected}")
        return model
