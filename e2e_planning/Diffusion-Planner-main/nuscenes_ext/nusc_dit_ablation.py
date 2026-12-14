"""Ablation family for slot-subset input.

Six variants:
    v3 → slots [0]        (avoid_collision only)
    v4 → slots [1]        (least_likely_incident only)
    v5 → slots [2]        (safest_action only)
    v6 → slots [0, 1]     (avoid + least)
    v7 → slots [0, 2]     (avoid + safest)
    v8 → slots [1, 2]     (least + safest)

The model reuses v2's DiT, but the DecisionEncoder is subsetted: only the
Embedding tables for `active_slots` are instantiated, and forward reads only
those columns of the (B, 3) decisions tensor. Everything else — cross-attn
vision context, ego lcf, ego hist, cmd condition, VPSDE sampler — is identical
to v2.

Rationale for a single-file family (rather than 6 duplicated files):
* All variants share ≥95% of code; keeping them in one place removes drift risk.
* Persisting `variant` into args.json lets eval reconstruct the exact geometry.
"""
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn
from timm.models.layers import Mlp

from diffusion_planner.model.diffusion_utils.sampling import dpm_sampler
from diffusion_planner.model.diffusion_utils.sde import VPSDE_linear
from diffusion_planner.model.module.dit import FinalLayer, TimestepEmbedder

from nuscenes_ext.nusc_dit import DiTBlockNoSelfAttn, VisionProjector
from nuscenes_ext.nusc_dit_v2 import DECISION_VOCAB_SIZE

TEMPLATE_ORDER = ("avoid_collision", "least_likely_incident", "safest_action")

VARIANT_SLOTS = {
    "v3": (0,),
    "v4": (1,),
    "v5": (2,),
    "v6": (0, 1),
    "v7": (0, 2),
    "v8": (1, 2),
}


def resolve_slots(variant: str) -> tuple:
    if variant not in VARIANT_SLOTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {list(VARIANT_SLOTS)}")
    return VARIANT_SLOTS[variant]


class SubsetDecisionEncoder(nn.Module):
    """Only build Embedding tables for `active_slots`. Sum + LN + MLP → (B, D)."""
    def __init__(self, hidden_dim: int, active_slots: Sequence[int],
                 vocab_size: int = DECISION_VOCAB_SIZE):
        super().__init__()
        assert len(active_slots) > 0
        self.active_slots = tuple(active_slots)
        self.embs = nn.ModuleDict({
            str(s): nn.Embedding(vocab_size, hidden_dim) for s in self.active_slots
        })
        for e in self.embs.values():
            nn.init.normal_(e.weight, mean=0.0, std=0.02)
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, decisions: torch.Tensor) -> torch.Tensor:
        # decisions: (B, 3) long — always full 3 slots from dataset, we slice here
        assert decisions.dim() == 2 and decisions.size(1) == 3, decisions.shape
        e = 0
        for s in self.active_slots:
            e = e + self.embs[str(s)](decisions[:, s])
        return self.mlp(self.norm(e))


class ConditionEncoderAblation(nn.Module):
    def __init__(self, hidden_dim: int, ego_lcf_dim: int, hist_ts: int,
                 n_cmd: int, active_slots: Sequence[int]):
        super().__init__()
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.lcf_encoder = nn.Sequential(
            nn.Linear(ego_lcf_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.hist_encoder = nn.Sequential(
            nn.Linear(hist_ts * 2, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cmd_emb = nn.Embedding(n_cmd, hidden_dim)
        self.decision_encoder = SubsetDecisionEncoder(hidden_dim, active_slots)
        self.fuse = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t, ego_lcf, ego_hist, cmd, decisions):
        t_emb = self.t_embedder(t)
        lcf_emb = self.lcf_encoder(ego_lcf)
        hist_emb = self.hist_encoder(ego_hist.reshape(ego_hist.size(0), -1))
        cmd_emb = self.cmd_emb(cmd)
        dec_emb = self.decision_encoder(decisions)
        fused = self.fuse(torch.cat([lcf_emb, hist_emb, cmd_emb, dec_emb], dim=-1))
        return t_emb + fused


class NuscDiTAblation(nn.Module):
    def __init__(self, config, active_slots: Sequence[int]):
        super().__init__()
        H = config.hidden_dim
        self.output_dim = config.fut_ts * 2
        self.vision_projector = VisionProjector(vision_dim=config.vision_dim, hidden_dim=H)
        self.condition = ConditionEncoderAblation(
            hidden_dim=H,
            ego_lcf_dim=config.ego_lcf_dim,
            hist_ts=config.his_ts,
            n_cmd=config.n_command,
            active_slots=active_slots,
        )
        self.preproj = Mlp(in_features=self.output_dim, hidden_features=512,
                           out_features=H, act_layer=nn.GELU, drop=0.0)
        self.blocks = nn.ModuleList([
            DiTBlockNoSelfAttn(H, config.num_heads, config.decoder_drop_path_rate)
            for _ in range(config.decoder_depth)
        ])
        self.final_layer = FinalLayer(H, self.output_dim)
        self._sde = VPSDE_linear()
        self._model_type = config.diffusion_model_type
        assert self._model_type in ("x_start", "score")

    @property
    def sde(self):
        return self._sde

    @property
    def marginal_prob_std(self):
        return self._sde.marginal_prob_std

    @property
    def model_type(self):
        return self._model_type

    def forward(self, x_flat, t, cross_c, ego_lcf, ego_hist, cmd, decisions):
        y = self.condition(t, ego_lcf, ego_hist, cmd, decisions)
        x = self.preproj(x_flat)
        for blk in self.blocks:
            x = blk(x, cross_c, y)
        out = self.final_layer(x, y)
        if self._model_type == "score":
            return out / (self._sde.marginal_prob_std(t)[:, None, None] + 1e-6)
        return out


class NuscDiffusionPlannerAblation(nn.Module):
    """Top-level ablation planner. Same interface as v2, plus a `variant` attribute."""
    def __init__(self, config, variant: str):
        super().__init__()
        self.config = config
        self.variant = variant
        self.active_slots = resolve_slots(variant)
        self.dit = NuscDiTAblation(config, self.active_slots)
        self.fut_ts = config.fut_ts
        self._init_weights()

    def _init_weights(self):
        def _basic(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.apply(_basic)
        nn.init.normal_(self.dit.condition.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.dit.condition.t_embedder.mlp[2].weight, std=0.02)
        for blk in self.dit.blocks:
            nn.init.constant_(blk.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(blk.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.dit.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.dit.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.dit.final_layer.proj[-1].weight, 0)
        nn.init.constant_(self.dit.final_layer.proj[-1].bias, 0)

    @property
    def sde(self):
        return self.dit.sde

    def forward(self, batch):
        # Enter via Module.__call__ so DDP can prepare gradient synchronization.
        return self.forward_train(batch)

    def forward_train(self, batch, eps: float = 1e-3):
        vision = batch["vision"]
        ego_lcf = batch["ego_lcf"]
        ego_hist = batch["ego_hist"]
        cmd = batch["cmd"]
        decisions = batch["decisions"]
        fut_norm = batch["fut_abs_norm"]
        B = fut_norm.size(0)

        cross_c = self.dit.vision_projector(vision)
        x0 = fut_norm.reshape(B, 1, -1)

        t = torch.rand(B, device=x0.device) * (1.0 - eps) + eps
        z = torch.randn_like(x0)
        mean, std = self.dit.sde.marginal_prob(x0, t)
        std = std.view(-1, *([1] * (x0.dim() - 1)))
        xT = mean + std * z

        pred = self.dit.forward(xT, t, cross_c, ego_lcf, ego_hist, cmd, decisions)
        return {"pred": pred, "x0": x0, "z": z, "std": std, "t": t}

    @torch.no_grad()
    def sample(self, batch):
        vision = batch["vision"]
        ego_lcf = batch["ego_lcf"]
        ego_hist = batch["ego_hist"]
        cmd = batch["cmd"]
        decisions = batch["decisions"]
        B = vision.size(0)
        device = vision.device
        cross_c = self.dit.vision_projector(vision)

        class _ModelWrap(nn.Module):
            def __init__(self_, dit):
                super().__init__()
                self_.dit = dit
            @property
            def model_type(self_):
                return self_.dit.model_type
            def forward(self_, x, t, cross_c, ego_lcf, ego_hist, cmd, decisions):
                return self_.dit.forward(x, t, cross_c, ego_lcf, ego_hist, cmd, decisions)

        model_wrap = _ModelWrap(self.dit).to(device)
        xT = torch.randn(B, 1, self.fut_ts * 2, device=device) * 0.5
        x0 = dpm_sampler(
            model_wrap, xT,
            other_model_params={
                "cross_c": cross_c, "ego_lcf": ego_lcf, "ego_hist": ego_hist,
                "cmd": cmd, "decisions": decisions,
            },
            diffusion_steps=self.config.diffusion_steps,
        )
        return x0.reshape(B, self.fut_ts, 2)
