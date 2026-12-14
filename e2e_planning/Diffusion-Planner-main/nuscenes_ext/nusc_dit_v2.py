"""v2 model: reuses v1's DiT and adds a DecisionEncoder.

DecisionEncoder:
    3 independent nn.Embedding(9, D) tables (one per template slot)
    → sum the 3 embeddings elementwise           (permutation-agnostic across templates
                                                  is OK here because each slot has its own
                                                  table; sum retains slot-conditional
                                                  semantics while sharing D)
    → LN + MLP(D → D) with tanh gate         → decision_emb (B, D)

Fusion with existing v1 condition tokens:
    y = TimestepEmbedder(t)
        + MLP( [ ego_lcf_emb, hist_emb, cmd_emb, decision_emb ] )   # concat then project
"""
from typing import Optional

import torch
import torch.nn as nn
from timm.models.layers import Mlp

from diffusion_planner.model.diffusion_utils.sampling import dpm_sampler
from diffusion_planner.model.diffusion_utils.sde import VPSDE_linear
from diffusion_planner.model.module.dit import (
    FinalLayer,
    TimestepEmbedder,
    modulate,
)

from nuscenes_ext.nusc_dit import DiTBlockNoSelfAttn, VisionProjector

DECISION_VOCAB_SIZE = 9
N_TEMPLATES = 3


class DecisionEncoder(nn.Module):
    """Encode a (B, 3) long tensor of decision indices into (B, D)."""
    def __init__(self, hidden_dim: int = 192,
                 vocab_size: int = DECISION_VOCAB_SIZE,
                 n_templates: int = N_TEMPLATES):
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(vocab_size, hidden_dim) for _ in range(n_templates)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        for e in self.embs:
            nn.init.normal_(e.weight, mean=0.0, std=0.02)

    def forward(self, decisions: torch.Tensor) -> torch.Tensor:
        # decisions: (B, 3) long
        assert decisions.dim() == 2 and decisions.size(1) == len(self.embs), decisions.shape
        e = 0
        for i, emb in enumerate(self.embs):
            e = e + emb(decisions[:, i])
        return self.mlp(self.norm(e))


class ConditionEncoderV2(nn.Module):
    """Timestep + ego_lcf + hist + cmd + decisions → adaLN condition (B, D)."""
    def __init__(self, hidden_dim=192, ego_lcf_dim=6, hist_ts=4, n_cmd=3):
        super().__init__()
        self.hidden_dim = hidden_dim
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
        self.decision_encoder = DecisionEncoder(hidden_dim)
        # 4 → 1 fusion (lcf, hist, cmd, decision)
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


class NuscDiTV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = config.hidden_dim
        self.output_dim = config.fut_ts * 2
        self.vision_projector = VisionProjector(vision_dim=config.vision_dim, hidden_dim=H)
        self.condition = ConditionEncoderV2(
            hidden_dim=H,
            ego_lcf_dim=config.ego_lcf_dim,
            hist_ts=config.his_ts,
            n_cmd=config.n_command,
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


class NuscDiffusionPlannerV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dit = NuscDiTV2(config)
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
        # DiT-Zero style init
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
                "cross_c": cross_c,
                "ego_lcf": ego_lcf,
                "ego_hist": ego_hist,
                "cmd": cmd,
                "decisions": decisions,
            },
            diffusion_steps=self.config.diffusion_steps,
        )
        return x0.reshape(B, self.fut_ts, 2)
