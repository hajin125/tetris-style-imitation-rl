"""Residual spatial policy: condition the field, then query each candidate's cells.

Consumes only schema-v3 decision-time inputs. Geometry is reconstructed from
candidate piece/rotation/physical-x/y, without reading the demonstrated action.
"""
import torch
from torch import nn
import torch.nn.functional as F
from engine.pieces import TETROMINO_BLOCKS, PieceType
from .policy import candidate_policy


class ConditionedBlock(nn.Module):
    def __init__(self, channels, context_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.condition = nn.Linear(context_dim, channels * 2)

    def forward(self, field, context):
        scale, shift = self.condition(context).chunk(2, -1)
        value = self.norm1(field) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        value = self.conv1(F.silu(value))
        value = self.conv2(F.silu(self.norm2(value)))
        return field + value


class SpatialPolicy(nn.Module):
    def __init__(self, channels: int = 48, blocks: int = 4, context_dim: int = 128,
                 hidden_dim: int = 256, dropout: float = 0.1, label_smoothing: float = 0.):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.piece_emb = nn.Embedding(8, 16)
        # Current, hold, queue(5), history(4) embeddings, history attributes,
        # garbage, combo/B2B, and opponent column heights/occupancy.
        context_size = 11 * 16 + 4 * (4 + 10 + 5) + 4 + 20
        self.context = nn.Sequential(nn.Linear(context_size, context_dim), nn.LayerNorm(context_dim),
            nn.SiLU(), nn.Linear(context_dim, context_dim), nn.SiLU())
        self.stem = nn.Conv2d(4, channels, 3, padding=1)
        self.blocks = nn.ModuleList([ConditionedBlock(channels, context_dim) for _ in range(blocks)])
        self.global_field = nn.Sequential(nn.AvgPool2d((4, 1)), nn.Flatten(),
            nn.Linear(channels * 100, context_dim), nn.LayerNorm(context_dim), nn.SiLU())
        self.spatial_head = nn.Conv2d(channels, 7 * 4, 1)
        self.score = nn.Sequential(nn.Linear(channels * 4 + context_dim * 2 + 16 + 4 + 10 + 20, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        geometry = torch.tensor([[TETROMINO_BLOCKS[PieceType(p)][r] for r in range(4)] for p in range(7)])
        geometry[..., 0] -= geometry[..., 0].amin(-1, keepdim=True)
        self.register_buffer('geometry', geometry, persistent=False)
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 40), torch.linspace(-1, 1, 10), indexing='ij')
        self.register_buffer('coordinates', torch.stack((xx, yy))[None], persistent=False)

    def forward(self, board, opp_board, current_piece, hold_piece, next_queue, history,
                history_lengths, incoming_garbage, state_features, cand_piece, cand_rot,
                cand_x, cand_y, cand_hold_used, cand_features, cand_col_deltas, cand_mask,
                target_idx=None, context_delta=None, field_delta=None, candidate_delta=None, **_extra):
        b, k = cand_piece.shape
        history_mask = torch.arange(history.shape[1], device=board.device)[None] < history_lengths[:, None]
        hist_emb = self.piece_emb(history[:, :, 0]) * history_mask[:, :, None]
        hist_attributes = torch.cat([F.one_hot(history[:, :, 1], 4), F.one_hot(history[:, :, 2], 10),
                                     F.one_hot(history[:, :, 3], 5)], -1).float() * history_mask[:, :, None]
        row_numbers = torch.arange(1, 41, device=board.device)[None, :, None]
        opp_heights = (opp_board[:, 0] * row_numbers).amax(1) / 40
        context = self.context(torch.cat([self.piece_emb(current_piece), self.piece_emb(hold_piece),
            self.piece_emb(next_queue).flatten(1), hist_emb.flatten(1), hist_attributes.flatten(1),
            incoming_garbage, state_features, opp_heights, opp_board[:, 0].mean(1)], -1))
        if context_delta is not None:
            context = context + context_delta
        field = self.stem(torch.cat([board, opp_board, self.coordinates.expand(b, -1, -1, -1)], 1))
        if field_delta is not None:
            field = field + field_delta
        for block in self.blocks:
            field = block(field, context)
        global_field = self.global_field(field)
        geometry = self.geometry[cand_piece.clamp(0, 6), cand_rot]
        x = cand_x[:, :, None] + geometry[..., 0]
        y = cand_y.long()[:, :, None] + geometry[..., 1]
        index = y.clamp(0, 39) * 10 + x.clamp(0, 9)
        local = field.flatten(2).gather(2, index.flatten(1)[:, None].expand(-1, field.shape[1], -1))
        local = local.view(b, field.shape[1], k, 4).permute(0, 2, 3, 1).flatten(2)
        features = torch.cat([local, context[:, None].expand(-1, k, -1),
            global_field[:, None].expand(-1, k, -1), self.piece_emb(cand_piece),
            F.one_hot(cand_rot, 4), F.one_hot(cand_x.clamp(0, 9), 10), cand_hold_used,
            cand_features, cand_col_deltas, cand_y[:, :, None] / 40], -1)
        pair_scores = self.condition_candidate_scores(features, cand_mask, field, context)
        spatial = self.spatial_head(field).flatten(2)
        anchor = y.amin(-1).clamp(0, 39) * 10 + cand_x.clamp(0, 9)
        action_channel = cand_piece.clamp(0, 6) * 4 + cand_rot
        spatial_scores = spatial.flatten(1).gather(1, action_channel * 400 + anchor)
        logits = pair_scores + spatial_scores
        if candidate_delta is not None:
            logits = logits + candidate_delta
        return self.finish_policy(logits, cand_mask, target_idx, features, context,
                                  global_field, cand_hold_used, cand_x)

    def finish_policy(self, logits, mask, target_idx, features, context,
                      global_field, hold_used, columns):
        return candidate_policy(logits, mask, target_idx, self.label_smoothing)

    def score_candidates(self, features, mask):
        return self.score(features).squeeze(-1)

    def condition_candidate_scores(self, features, mask, field, context):
        return self.score_candidates(features, mask)
