"""Schema-v4 SpatialPolicy with Zero-Init Residual Adapters preserving v29 pretraining 100%.

Extensions over schema-v3 SpatialPolicy (all residual branches zero-initialized at Epoch 0):
  1. garbage_stem    : Conv2d(2 -> channels, 3x3, zero-init) over [board_garbage, opp_board_garbage]
  2. context_adapter : MLP(v4_context[23] -> context_dim, final layer zero-init) -> context_delta
  3. cand_adapter    : MLP([cand_v4[10], context, v4_context] -> 1, final layer zero-init) -> candidate_delta
  4. set_attn (opt.) : Lightweight 1-layer Cross-Candidate Self-Attention over legal moves (zero-init out)
"""
from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F

from models.spatial_policy import SpatialPolicy

V4_CONTEXT_DIM = 23
V4_CAND_DIM = 10


class CandidateSetAttention(nn.Module):
    """Lightweight 1-layer Cross-Candidate Set-Attention residual (zero-init output projection)."""

    def __init__(self, in_dim: int, d_model: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_proj = nn.Linear(d_model, 1)
        # Zero-init output layer so Epoch 0 preserves v29 logits identically
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, cand_repr: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(cand_repr)
        h = self.norm1(x)
        # key_padding_mask=True ignores padded slots
        attn_out, _ = self.attn(h, h, h, key_padding_mask=~cand_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return self.out_proj(x).squeeze(-1)


class SpatialPolicyV4(SpatialPolicy):
    """Schema-v4 policy with Zero-Init Residual Adapters on top of pretrained SpatialPolicy."""

    feature_schema = 4

    def __init__(
        self,
        channels: int = 48,
        blocks: int = 4,
        context_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        label_smoothing: float = 0.0,
        v4_context_dim: int = V4_CONTEXT_DIM,
        v4_cand_dim: int = V4_CAND_DIM,
        use_set_attn: bool = False,
        set_attn_dim: int = 64,
        set_attn_heads: int = 4,
    ):
        super().__init__(
            channels=channels,
            blocks=blocks,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            label_smoothing=label_smoothing,
        )
        self.v4_context_dim = v4_context_dim
        self.v4_cand_dim = v4_cand_dim
        self.use_set_attn = bool(use_set_attn)
        self.set_attn_dim = set_attn_dim
        self.set_attn_heads = set_attn_heads

        # 1. Parallel zero-init 2-channel garbage stem (mathematically identical to 4->6 channel stem)
        self.garbage_stem = nn.Conv2d(2, channels, kernel_size=3, padding=1, bias=False)
        nn.init.zeros_(self.garbage_stem.weight)

        # 2. Zero-init context residual adapter
        self.context_adapter = nn.Sequential(
            nn.Linear(v4_context_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, context_dim),
        )
        nn.init.zeros_(self.context_adapter[-1].weight)
        nn.init.zeros_(self.context_adapter[-1].bias)

        # 3. Zero-init candidate tactical residual adapter (sees cand_v4 + context + v4_context)
        cand_in = v4_cand_dim + context_dim + v4_context_dim
        self.cand_adapter = nn.Sequential(
            nn.Linear(cand_in, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )
        nn.init.zeros_(self.cand_adapter[-1].weight)
        nn.init.zeros_(self.cand_adapter[-1].bias)

        # 4. Optional lightweight 1-layer Cross-Candidate Set-Attention
        if self.use_set_attn:
            # Input per candidate: base pair_score (1) + cand_v4 (10) + cand_features (8) + cand_hold (1) + cand_col_deltas (10) + context_proj
            self.set_attn = CandidateSetAttention(
                in_dim=1 + v4_cand_dim + 8 + 1 + 10 + v4_context_dim,
                d_model=set_attn_dim,
                num_heads=set_attn_heads,
                dropout=dropout,
            )
        else:
            self.set_attn = None

    def v4_adapter_parameters(self):
        """Return parameters belonging strictly to the new v4 residual adapters."""
        mods = [self.garbage_stem, self.context_adapter, self.cand_adapter]
        if self.set_attn is not None:
            mods.append(self.set_attn)
        for m in mods:
            yield from m.parameters()

    def base_backbone_parameters(self):
        """Return parameters inherited from the pretrained v3 SpatialPolicy backbone."""
        adapter_ids = {id(p) for p in self.v4_adapter_parameters()}
        for p in self.parameters():
            if id(p) not in adapter_ids:
                yield p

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

        # Residual 1: garbage channels into stem
        gb_delta = self.garbage_stem(torch.cat([board_garbage, opp_board_garbage], dim=1))
        total_field_delta = gb_delta if field_delta is None else (field_delta + gb_delta)

        # Residual 2: v4 context delta
        ctx_delta = self.context_adapter(v4_context)
        total_ctx_delta = ctx_delta if context_delta is None else (context_delta + ctx_delta)

        # Base forward up through spatial + pair scoring (preserving exact SpatialPolicy math)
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
        pair_scores = self.condition_candidate_scores(features, cand_mask, field, context)
        spatial = self.spatial_head(field).flatten(2)
        anchor = y.amin(-1).clamp(0, 39) * 10 + cand_x.clamp(0, 9)
        action_channel = cand_piece.clamp(0, 6) * 4 + cand_rot
        spatial_scores = spatial.flatten(1).gather(1, action_channel * 400 + anchor)
        base_logits = pair_scores + spatial_scores

        # Residual 3: candidate tactical adapter
        ctx_exp = context[:, None].expand(-1, k, -1)
        v4_ctx_exp = v4_context[:, None].expand(-1, k, -1)
        cand_delta = self.cand_adapter(torch.cat([cand_v4_features, ctx_exp, v4_ctx_exp], dim=-1)).squeeze(-1)

        # Residual 4: optional cross-candidate Set-Attention
        if self.set_attn is not None:
            set_in = torch.cat(
                [
                    base_logits.unsqueeze(-1),
                    cand_v4_features,
                    cand_features,
                    cand_hold_used,
                    cand_col_deltas,
                    v4_ctx_exp,
                ],
                dim=-1,
            )
            cand_delta = cand_delta + self.set_attn(set_in, cand_mask)

        logits = base_logits + cand_delta
        if candidate_delta is not None:
            logits = logits + candidate_delta

        return self.finish_policy(
            logits, cand_mask, target_idx, features, context, global_field, cand_hold_used, cand_x
        )

    @classmethod
    def from_v3_checkpoint(
        cls,
        ckpt_path: str,
        *,
        use_set_attn: bool = False,
        dropout: Optional[float] = None,
        device: str = "cpu",
    ) -> "SpatialPolicyV4":
        """Initialize SpatialPolicyV4 from a pretrained v3 checkpoint (e.g., v29) with 100% weight preservation."""
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        margs = dict(ck.get("model_args", {}))
        if dropout is not None:
            margs["dropout"] = dropout
        margs["use_set_attn"] = bool(use_set_attn)
        model = cls(**margs).to(device)
        missing, unexpected = model.load_state_dict(ck["model_state"], strict=False)
        # Ensure every missing key belongs strictly to the new zero-init v4 adapters
        allowed_prefixes = ("garbage_stem.", "context_adapter.", "cand_adapter.", "set_attn.")
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(f"Unexpected v3->v4 weight mismatch: missing={bad_missing}, unexpected={unexpected}")
        model.base_model_args = margs
        return model
