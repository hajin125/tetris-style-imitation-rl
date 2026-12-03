"""Score legal placements from their post-clear occupancy and hole structure."""
import torch
from torch import nn
import torch.nn.functional as F
from engine.pieces import TETROMINO_BLOCKS, PieceType
from .policy import candidate_policy


class AfterstatePolicy(nn.Module):
    def __init__(self, channels: int = 12, context_dim: int = 96, hidden_dim: int = 128,
                 dropout: float = .25, label_smoothing: float = .02):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.piece_emb = nn.Embedding(8, 16)
        self.context = nn.Sequential(nn.Linear(11*16+4*19+4+20, context_dim),
            nn.LayerNorm(context_dim), nn.SiLU(), nn.Dropout(dropout))
        self.field = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(), nn.AvgPool2d((2, 1)),
            nn.Conv2d(channels, channels*2, 3, padding=1), nn.SiLU(), nn.AvgPool2d((2, 1)),
            nn.Flatten(), nn.Linear(channels*2*100, context_dim), nn.LayerNorm(context_dim),
            nn.SiLU(), nn.Dropout(dropout))
        # Heights, holes, bumpiness, row-fill profile, legal-candidate features,
        # plus the same decision-time queue/history context for each candidate.
        self.score = nn.Sequential(nn.Linear(context_dim*2+16+4+10+20+10*3+40, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        geometry = torch.tensor([[TETROMINO_BLOCKS[PieceType(p)][r] for r in range(4)] for p in range(7)])
        geometry[..., 0] -= geometry[..., 0].amin(-1, keepdim=True)
        self.register_buffer('geometry', geometry, persistent=False)

    def afterstates(self, board, cand_piece, cand_rot, cand_x, cand_y, cand_mask):
        """Reconstruct occupancy only; spin/attack identity stays in candidate features."""
        rows, candidates = cand_mask.nonzero(as_tuple=True)
        original = board[rows, 0].bool()
        occupied = original.flatten(1).clone()
        shape = self.geometry[cand_piece[rows, candidates], cand_rot[rows, candidates]]
        x = cand_x[rows, candidates, None] + shape[..., 0]
        y = cand_y[rows, candidates, None].long() + shape[..., 1]
        occupied.scatter_(1, y*10+x, True)
        occupied = occupied.view(-1, 40, 10)
        full = occupied.all(-1)
        row_index = torch.arange(40, device=board.device)[None].expand(len(rows), -1)
        order = (row_index + full.long()*40).argsort(-1)
        after = occupied.gather(1, order[:, :, None].expand(-1, -1, 10))
        after = after & (row_index < (40-full.sum(-1))[:, None])[:, :, None]
        return rows, candidates, original, after

    def forward(self, board, opp_board, current_piece, hold_piece, next_queue, history,
                history_lengths, incoming_garbage, state_features, cand_piece, cand_rot,
                cand_x, cand_y, cand_hold_used, cand_features, cand_col_deltas, cand_mask,
                target_idx=None):
        mask = torch.arange(4, device=board.device)[None] < history_lengths[:, None]
        embedded_history = self.piece_emb(history[:, :, 0]) * mask[:, :, None]
        attributes = torch.cat([F.one_hot(history[:, :, 1], 4), F.one_hot(history[:, :, 2], 10),
            F.one_hot(history[:, :, 3], 5)], -1).float() * mask[:, :, None]
        row_numbers = torch.arange(1, 41, device=board.device)[None, :, None]
        opponent_heights = (opp_board[:, 0]*row_numbers).amax(1)/40
        context = self.context(torch.cat([self.piece_emb(current_piece), self.piece_emb(hold_piece),
            self.piece_emb(next_queue).flatten(1), embedded_history.flatten(1), attributes.flatten(1),
            incoming_garbage, state_features, opponent_heights, opp_board[:, 0].mean(1)], -1))
        rows, candidates, before, after = self.afterstates(board, cand_piece, cand_rot, cand_x, cand_y, cand_mask)
        holes = (after.flip(1).cumsum(1).flip(1) > 0) & ~after
        heights = (after*row_numbers).amax(1)/40
        differences = F.pad(heights[:, 1:]-heights[:, :-1], (0, 1))
        field = self.field(torch.stack([before, after, holes], 1).float())
        features = torch.cat([context[rows], field, self.piece_emb(cand_piece[rows, candidates]),
            F.one_hot(cand_rot[rows, candidates], 4), F.one_hot(cand_x[rows, candidates], 10),
            cand_hold_used[rows, candidates], cand_features[rows, candidates],
            cand_col_deltas[rows, candidates], cand_y[rows, candidates, None]/40,
            heights, holes.float().sum(1)/40, differences, after.float().mean(-1)], -1)
        values = self.score(features).squeeze(-1)
        logits = values.new_zeros(cand_mask.shape).index_put((rows, candidates), values)
        return candidate_policy(logits, cand_mask, target_idx, self.label_smoothing)
