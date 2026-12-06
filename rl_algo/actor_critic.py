"""Actor-Critic wrapper over SpatialPolicy (v3) with exact variable-K Categorical KL utilities."""
import copy
import torch
from torch import nn
import torch.nn.functional as F

from dataset import FEATURE_SCHEMA
from models.spatial_policy import SpatialPolicy
from models.spatial_policy_v4 import SpatialPolicyV4
from models.spatial_policy_v5 import SpatialAfterstateV5


def masked_log_prob_entropy(logits: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor):
    """Compute log pi(a|s) and entropy H(pi(.|s)) over variable-K legal candidates."""
    safe_logits = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(safe_logits, dim=-1)
    probs = log_probs.exp().masked_fill(~mask, 0.0)
    act_log_prob = log_probs.gather(1, actions[:, None]).squeeze(1)
    entropy = -(probs * log_probs.masked_fill(~mask, 0.0)).sum(dim=-1)
    return act_log_prob, entropy


def exact_categorical_kl(logits_p: torch.Tensor, logits_q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-state exact analytical KL(P || Q) over variable-K legal candidates (shape [B])."""
    log_p = F.log_softmax(logits_p.masked_fill(~mask, -1e9), dim=-1)
    log_q = F.log_softmax(logits_q.masked_fill(~mask, -1e9), dim=-1)
    p = log_p.exp().masked_fill(~mask, 0.0)
    kl = (p * (log_p - log_q)).masked_fill(~mask, 0.0).sum(dim=-1)
    return kl.clamp_min(0.0)


class SpatialActorCritic(SpatialPolicy):
    """SpatialPolicy augmented with a Value Head on (context, global_field) for KL-PPO.

    Dropout is forced to 0.0 so rollout log_probs match update log_probs identically
    (ratio == 1.0 on epoch 0). Exporting strips value_head for full compatibility with
    inference.load_model() and web_server.py.
    """

    def __init__(self, channels: int = 48, blocks: int = 4, context_dim: int = 128,
                 hidden_dim: int = 256, dropout: float = 0.0, label_smoothing: float = 0.0,
                 value_hidden: int = 256):
        super().__init__(
            channels=channels,
            blocks=blocks,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=0.0,  # Disable dropout for exact on-policy PPO/GRPO ratios
            label_smoothing=0.0,
        )
        self._base_model_args = {
            "channels": channels,
            "blocks": blocks,
            "context_dim": context_dim,
            "hidden_dim": hidden_dim,
            "dropout": 0.0,
            "label_smoothing": 0.0,
        }
        self.detach_value_backbone = False
        self.value_head = nn.Sequential(
            nn.Linear(context_dim * 2, value_hidden),
            nn.LayerNorm(value_hidden),
            nn.SiLU(),
            nn.Linear(value_hidden, value_hidden // 2),
            nn.SiLU(),
            nn.Linear(value_hidden // 2, 1),
        )
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.value_head[-1].bias)

    def finish_policy(self, logits, mask, target_idx, features, context,
                      global_field, hold_used, columns):
        out = super().finish_policy(logits, mask, target_idx, features, context,
                                    global_field, hold_used, columns)
        state_vec = torch.cat([context, global_field], dim=-1)
        if self.detach_value_backbone:
            state_vec = state_vec.detach()
        out["value"] = self.value_head(state_vec).squeeze(-1)
        return out

    def policy_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("value_head.")]

    def value_parameters(self):
        return list(self.value_head.parameters())

    @classmethod
    def from_bc_checkpoint(cls, path: str, device: torch.device) -> "SpatialActorCritic":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        margs = dict(ckpt.get("model_args", {}))
        margs["dropout"] = 0.0
        margs["label_smoothing"] = 0.0
        model = cls(**margs).to(device)
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("value_head.")]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint weight mismatch: missing={bad_missing}, unexpected={unexpected}")
        return model

    def export_policy_checkpoint(self, config: dict, meta: dict) -> dict:
        """Export standard v3 SpatialPolicy checkpoint loadable by inference.load_model()."""
        policy_state = {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("value_head.")
        }
        return {
            "feature_schema": FEATURE_SCHEMA,
            "model_type": "v3",
            "model_args": copy.deepcopy(self._base_model_args),
            "model_state": policy_state,
            "epoch": meta.get("update", 0),
            "best_top1": meta.get("val_top1"),
            "rl_meta": copy.deepcopy(meta),
            "config": {
                "player": "5han",
                "model_type": "v3",
                "model_args": copy.deepcopy(self._base_model_args),
                "feature_variant": None,
                **copy.deepcopy(config),
            },
        }


class SpatialActorCriticV4(SpatialPolicyV4):
    """SpatialPolicyV4 augmented with a Value Head on (context, global_field) for Step 4/5 RL.

    Supports loading offline-pretrained critic weights (`load_critic_checkpoint`) and exports
    clean schema-v4 SpatialPolicyV4 checkpoints loadable natively by inference.load_model().
    """

    def __init__(
        self,
        channels: int = 48,
        blocks: int = 4,
        context_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.0,
        label_smoothing: float = 0.0,
        v4_context_dim: int = 23,
        v4_cand_dim: int = 10,
        use_set_attn: bool = False,
        set_attn_dim: int = 64,
        set_attn_heads: int = 4,
        value_hidden: int = 256,
    ):
        super().__init__(
            channels=channels,
            blocks=blocks,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=0.0,  # Disable dropout for exact on-policy PPO/GRPO ratios
            label_smoothing=0.0,
            v4_context_dim=v4_context_dim,
            v4_cand_dim=v4_cand_dim,
            use_set_attn=use_set_attn,
            set_attn_dim=set_attn_dim,
            set_attn_heads=set_attn_heads,
        )
        self._base_model_args = {
            "channels": channels,
            "blocks": blocks,
            "context_dim": context_dim,
            "hidden_dim": hidden_dim,
            "dropout": 0.0,
            "label_smoothing": 0.0,
            "v4_context_dim": v4_context_dim,
            "v4_cand_dim": v4_cand_dim,
            "use_set_attn": bool(use_set_attn),
            "set_attn_dim": set_attn_dim,
            "set_attn_heads": set_attn_heads,
        }
        self.detach_value_backbone = False
        self.value_head = nn.Sequential(
            nn.Linear(context_dim * 2, value_hidden),
            nn.LayerNorm(value_hidden),
            nn.SiLU(),
            nn.Linear(value_hidden, value_hidden // 2),
            nn.SiLU(),
            nn.Linear(value_hidden // 2, 1),
        )
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.value_head[-1].bias)

    def finish_policy(
        self, logits, mask, target_idx, features, context, global_field, hold_used, columns
    ):
        out = super().finish_policy(
            logits, mask, target_idx, features, context, global_field, hold_used, columns
        )
        state_vec = torch.cat([context, global_field], dim=-1)
        if self.detach_value_backbone:
            state_vec = state_vec.detach()
        out["value"] = self.value_head(state_vec).squeeze(-1)
        return out

    def policy_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("value_head.")]

    def value_parameters(self):
        return list(self.value_head.parameters())

    def load_critic_checkpoint(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        vstate = ck["value_head_state"] if isinstance(ck, dict) and "value_head_state" in ck else ck
        self.value_head.load_state_dict(vstate, strict=True)

    @classmethod
    def from_bc_checkpoint(cls, path: str, device: torch.device) -> "SpatialActorCriticV4":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        margs = dict(ckpt.get("model_args", {}))
        margs["dropout"] = 0.0
        margs["label_smoothing"] = 0.0
        model = cls(**margs).to(device)
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("value_head.")]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint weight mismatch: missing={bad_missing}, unexpected={unexpected}")
        return model

    def export_policy_checkpoint(self, config: dict, meta: dict) -> dict:
        """Export standard v4 SpatialPolicyV4 checkpoint loadable by inference.load_model()."""
        policy_state = {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("value_head.")
        }
        return {
            "feature_schema": 4,
            "model_type": "v4",
            "model_args": copy.deepcopy(self._base_model_args),
            "model_state": policy_state,
            "epoch": meta.get("update", 0),
            "best_top1": meta.get("val_top1"),
            "rl_meta": copy.deepcopy(meta),
            "config": {
                "player": "5han",
                "model_type": "v4",
                "feature_schema": 4,
                "model_args": copy.deepcopy(self._base_model_args),
                "feature_variant": None,
                **copy.deepcopy(config),
            },
        }


class SpatialActorCriticV5(SpatialAfterstateV5):
    """SpatialAfterstateV5 (BC v4) augmented with a Value Head on (context, global_field) for Stage 3 RL.

    Forces dropout=0.0 so on-policy PPO/GRPO importance ratios are exact (1.0 on epoch 0),
    supports offline-pretrained critic weights, and exports clean `v5_hybrid` policy checkpoints
    loadable natively by inference.load_model() and web_server.py.
    """

    def __init__(
        self,
        channels: int = 48,
        blocks: int = 4,
        context_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.0,
        label_smoothing: float = 0.0,
        v4_context_dim: int = 23,
        v4_cand_dim: int = 10,
        after_dim: int = 96,
        set_d_model: int = 160,
        set_layers: int = 2,
        set_heads: int = 4,
        use_set_attn: bool = False,
        value_hidden: int = 256,
    ):
        super().__init__(
            channels=channels,
            blocks=blocks,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=0.0,
            label_smoothing=0.0,
            v4_context_dim=v4_context_dim,
            v4_cand_dim=v4_cand_dim,
            after_dim=after_dim,
            set_d_model=set_d_model,
            set_layers=set_layers,
            set_heads=set_heads,
            use_set_attn=False,
        )
        self._base_model_args = copy.deepcopy(self.base_model_args)
        self._base_model_args["dropout"] = 0.0
        self._base_model_args["label_smoothing"] = 0.0
        self.detach_value_backbone = False
        self.value_head = nn.Sequential(
            nn.Linear(context_dim * 2, value_hidden),
            nn.LayerNorm(value_hidden),
            nn.SiLU(),
            nn.Linear(value_hidden, value_hidden // 2),
            nn.SiLU(),
            nn.Linear(value_hidden // 2, 1),
        )
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.value_head[-1].bias)

    def finish_policy(
        self, logits, mask, target_idx, features, context, global_field, hold_used, columns
    ):
        out = super().finish_policy(
            logits, mask, target_idx, features, context, global_field, hold_used, columns
        )
        state_vec = torch.cat([context, global_field], dim=-1)
        if self.detach_value_backbone:
            state_vec = state_vec.detach()
        out["value"] = self.value_head(state_vec).squeeze(-1)
        return out

    def policy_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("value_head.")]

    def value_parameters(self):
        return list(self.value_head.parameters())

    def load_critic_checkpoint(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        vstate = ck["value_head_state"] if isinstance(ck, dict) and "value_head_state" in ck else ck
        self.value_head.load_state_dict(vstate, strict=True)

    @classmethod
    def from_bc_checkpoint(cls, path: str, device: torch.device) -> "SpatialActorCriticV5":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        margs = dict(ckpt.get("model_args", {}))
        margs["dropout"] = 0.0
        margs["label_smoothing"] = 0.0
        model = cls(**margs).to(device)
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("value_head.")]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint weight mismatch: missing={bad_missing}, unexpected={unexpected}")
        return model

    def export_policy_checkpoint(self, config: dict, meta: dict) -> dict:
        """Export standard v5_hybrid SpatialAfterstateV5 checkpoint loadable by inference.load_model()."""
        policy_state = {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("value_head.")
        }
        return {
            "feature_schema": 4,
            "model_type": "v5_hybrid",
            "model_args": copy.deepcopy(self._base_model_args),
            "model_state": policy_state,
            "epoch": meta.get("update", 0),
            "best_top1": meta.get("val_top1"),
            "rl_meta": copy.deepcopy(meta),
            "config": {
                "player": "5han",
                "model_type": "v5_hybrid",
                "feature_schema": 4,
                "model_args": copy.deepcopy(self._base_model_args),
                "feature_variant": None,
                **copy.deepcopy(config),
            },
        }


def load_actor_critic(bc_ckpt: str, device: torch.device):
    """Instantiate SpatialActorCritic (v3), V4 (v4), or V5 (v5_hybrid) based on checkpoint metadata."""
    ck = torch.load(bc_ckpt, map_location="cpu", weights_only=True)
    if ck.get("model_type") == "v5_hybrid":
        return SpatialActorCriticV5.from_bc_checkpoint(bc_ckpt, device=device)
    if ck.get("feature_schema") == 4 or ck.get("model_type") == "v4":
        return SpatialActorCriticV4.from_bc_checkpoint(bc_ckpt, device=device)
    return SpatialActorCritic.from_bc_checkpoint(bc_ckpt, device=device)
