"""nuScenes-flavored DiT.

Compared with Diffusion-Planner's DiT (diffusion_planner/model/module/dit.py) the
differences are:

* P = 1 (single ego trajectory token) so the intra-token self-attention becomes a
  no-op — we drop it. The block shape is:
      adaLN → MLP1 → cross-attn(K,V=vision) → MLP2
  keeping the same shift/scale/gate adaLN-Zero conditioning as the original.

* Context (K,V for cross-attn) = projected vision patch tokens only (2016 tokens
  from the offline Qwen3.5-Vision cache).

* The adaLN condition `y` fuses timestep + ego-lcf + ego-history + command via a
  small MLP.

* Trajectory token payload = 6*2 = 12 (future 3s @ 2Hz, x-y only).

The diffusion process (VPSDE_linear) and DPM-Solver++ sampler are reused verbatim
from `diffusion_planner.model.diffusion_utils`.
"""
from typing import Optional

import torch
import torch.nn as nn
from timm.models.layers import Mlp

from diffusion_planner.model.diffusion_utils.sampling import dpm_sampler
from diffusion_planner.model.diffusion_utils.sde import VPSDE_linear
from diffusion_planner.model.module.dit import (
    DiTBlock as _OrigDiTBlock,
    FinalLayer,
    TimestepEmbedder,
    modulate,
)


class DiTBlockNoSelfAttn(nn.Module):
    """DiT block with intra-token self-attention removed (P=1 case)."""
    def __init__(self, dim=192, heads=6, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        self.norm2 = nn.LayerNorm(dim)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp1 = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                        act_layer=approx_gelu, drop=0.0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 4 * dim, bias=True),
        )
        self.norm3 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.norm4 = nn.LayerNorm(dim)
        self.mlp2 = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                        act_layer=approx_gelu, drop=0.0)

    def forward(self, x, cross_c, y):
        # y: (B, D)  → shift/scale/gate for MLP1
        shift_mlp, scale_mlp, gate_mlp, _unused = self.adaLN_modulation(y).chunk(4, dim=1)
        modulated = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp1(modulated)

        x = x + self.cross_attn(self.norm3(x), cross_c, cross_c)[0]
        x = x + self.mlp2(self.norm4(x))
        return x


class VisionProjector(nn.Module):
    def __init__(self, vision_dim=1024, hidden_dim=192):
        super().__init__()
        self.proj = nn.Linear(vision_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # v: (B, N, vision_dim) — may arrive as bf16 or fp32
        if v.dtype != self.proj.weight.dtype:
            v = v.to(self.proj.weight.dtype)
        return self.norm(self.proj(v))


class ConditionEncoder(nn.Module):
    """Fuses timestep + ego lcf + history + command → adaLN condition y."""
    def __init__(self, hidden_dim=192, ego_lcf_dim=6, hist_ts=4, n_cmd=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.lcf_encoder = nn.Sequential(
            nn.Linear(ego_lcf_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.hist_encoder = nn.Sequential(
            nn.Linear(hist_ts * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cmd_emb = nn.Embedding(n_cmd, hidden_dim)
        self.fuse = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t, ego_lcf, ego_hist, cmd):
        # t: (B,) diffusion time; ego_lcf: (B, D_lcf); ego_hist: (B, 4, 2); cmd: (B,)
        t_emb = self.t_embedder(t)                                          # (B, D)
        lcf_emb = self.lcf_encoder(ego_lcf)                                # (B, D)
        hist_emb = self.hist_encoder(ego_hist.reshape(ego_hist.size(0), -1))  # (B, D)
        cmd_emb = self.cmd_emb(cmd)                                         # (B, D)
        fused = self.fuse(torch.cat([lcf_emb, hist_emb, cmd_emb], dim=-1))  # (B, D)
        return t_emb + fused


class NuscDiT(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = config.hidden_dim
        self.output_dim = config.fut_ts * 2   # 12
        self.vision_projector = VisionProjector(vision_dim=config.vision_dim, hidden_dim=H)
        self.condition = ConditionEncoder(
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

    def forward(self, x_flat, t, cross_c, ego_lcf, ego_hist, cmd):
        """x_flat: (B, 1, output_dim); t: (B,); cross_c: (B, N, D); ego_lcf: (B, D_lcf);
        ego_hist: (B, 4, 2); cmd: (B,).
        Returns (B, 1, output_dim)."""
        y = self.condition(t, ego_lcf, ego_hist, cmd)
        x = self.preproj(x_flat)
        for blk in self.blocks:
            x = blk(x, cross_c, y)
        out = self.final_layer(x, y)
        if self._model_type == "score":
            return out / (self._sde.marginal_prob_std(t)[:, None, None] + 1e-6)
        return out


class NuscDiffusionPlanner(nn.Module):
    """Top-level: encode vision, run DiT for training or DPM-Solver++ for eval."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dit = NuscDiT(config)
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
        """Return (score_or_x0, x_start_norm, t) for the loss to consume.

        x_start_norm := normalized cumulative future positions (B, 1, output_dim=12).
        """
        vision = batch["vision"]                    # (B, 2016, 1024)
        ego_lcf = batch["ego_lcf"]                  # (B, D_lcf)
        ego_hist = batch["ego_hist"]                # (B, 4, 2)
        cmd = batch["cmd"]                          # (B,)
        fut_norm = batch["fut_abs_norm"]            # (B, 6, 2)
        B = fut_norm.size(0)

        cross_c = self.dit.vision_projector(vision)   # (B, 2016, D)
        x0 = fut_norm.reshape(B, 1, -1)               # (B, 1, 12)

        t = torch.rand(B, device=x0.device) * (1.0 - eps) + eps
        z = torch.randn_like(x0)
        mean, std = self.dit.sde.marginal_prob(x0, t)
        std = std.view(-1, *([1] * (x0.dim() - 1)))
        xT = mean + std * z

        pred = self.dit.forward(xT, t, cross_c, ego_lcf, ego_hist, cmd)
        # For x_start param, `pred` should approximate `x0`. For score, it's the score.
        return {
            "pred": pred, "x0": x0, "z": z, "std": std, "t": t,
        }

    @torch.no_grad()
    def sample(self, batch):
        """Run the DPM-Solver++ sampler and return normalized trajectory (B, 6, 2)."""
        vision = batch["vision"]
        ego_lcf = batch["ego_lcf"]
        ego_hist = batch["ego_hist"]
        cmd = batch["cmd"]
        B = vision.size(0)
        device = vision.device
        cross_c = self.dit.vision_projector(vision)

        # DPM sampler expects a callable: model(x, t, **model_kwargs).
        # We wrap our DiT so that it matches.
        class _ModelWrap(nn.Module):
            def __init__(self_, dit):
                super().__init__()
                self_.dit = dit

            @property
            def model_type(self_):
                return self_.dit.model_type

            def forward(self_, x, t, cross_c, ego_lcf, ego_hist, cmd):
                return self_.dit.forward(x, t, cross_c, ego_lcf, ego_hist, cmd)

        model_wrap = _ModelWrap(self.dit).to(device)
        xT = torch.randn(B, 1, self.fut_ts * 2, device=device) * 0.5

        x0 = dpm_sampler(
            model_wrap,
            xT,
            other_model_params={
                "cross_c": cross_c,
                "ego_lcf": ego_lcf,
                "ego_hist": ego_hist,
                "cmd": cmd,
            },
            diffusion_steps=self.config.diffusion_steps,
        )
        # x0: (B, 1, 12) normalized
        return x0.reshape(B, self.fut_ts, 2)
