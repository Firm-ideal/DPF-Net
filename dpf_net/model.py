# -*- coding: utf-8 -*-
"""Clean standalone definition of DPF-Net (gate-free decoupled-bottleneck architecture).

Zero legacy gate parameters (no pf_gate / ctx_gate). Supports the main architecture
(`ablation="none"`) and its 5 single-variable structural ablations.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

LOOKBACK = 96
HORIZON = 16
HIDDEN = 64
BN_HIDDEN = 8

ABLATIONS: Tuple[str, ...] = (
    "none",
    "wo_polarity",
    "wo_learned_weights",
    "wo_weather_ctx",
    "wo_decoupled_bottleneck",
    "wo_ma25_decomp",
    "wo_nonlinearity",
)

EXPECTED_PARAMS: Dict[str, Dict[str, int]] = {
    "PVOD": {
        "none": 8885,
        "wo_polarity": 8885,
        "wo_learned_weights": 8872,
        "wo_weather_ctx": 8592,
        "wo_decoupled_bottleneck": 9629,
        "wo_ma25_decomp": 7333,
        "wo_nonlinearity": 8885,
    },
    "SolarDB": {
        "none": 10164,
        "wo_polarity": 10164,
        "wo_learned_weights": 10152,
        "wo_weather_ctx": 9872,
        "wo_decoupled_bottleneck": 10908,
        "wo_ma25_decomp": 8612,
        "wo_nonlinearity": 10164,
    },
}


def moving_average(x: torch.Tensor, kernel: int = 25) -> torch.Tensor:
    """Replicate-edge 1D moving average along the temporal axis (dim=1)."""
    pad = (kernel - 1) // 2
    padded = torch.cat((x[:, :1].expand(-1, pad, -1), x, x[:, -1:].expand(-1, pad, -1)), dim=1)
    return F.avg_pool1d(padded.transpose(1, 2), kernel, stride=1).transpose(1, 2)


class DPFNet(nn.Module):
    """Decoupled Projection-Fusion Network (gate-free, prediction-space residual + bottleneck)."""

    def __init__(
        self,
        history_channels: int,
        future_channels: int,
        lookback: int = LOOKBACK,
        horizon: int = HORIZON,
        hidden: int = HIDDEN,
        bn_hidden: int = BN_HIDDEN,
        ablation: str = "none",
    ) -> None:
        super().__init__()
        if ablation not in ABLATIONS:
            raise ValueError(f"Unknown ablation: {ablation}")
        self.ablation = ablation
        self.history_channels = history_channels
        self.future_channels = future_channels
        self.lookback = lookback
        self.horizon = horizon
        self.hidden = hidden
        self.bn_hidden = bn_hidden

        w_ch = history_channels - 1
        if ablation == "wo_ma25_decomp":
            self.channel_proj: Optional[nn.Linear] = nn.Linear(lookback, horizon)
            self.channel_seasonal: Optional[nn.Linear] = None
            self.channel_trend: Optional[nn.Linear] = None
        else:
            self.channel_proj = None
            self.channel_seasonal = nn.Linear(lookback, horizon)
            self.channel_trend = nn.Linear(lookback, horizon)

        self.future_nwp = nn.Linear(future_channels * horizon, horizon)
        self.core = nn.Linear(2 * horizon, horizon)

        act_pf: nn.Module = nn.Identity() if ablation == "wo_nonlinearity" else nn.GELU()
        pf_in = 3 * horizon if ablation == "wo_decoupled_bottleneck" else 2 * horizon
        self.pf_residual = nn.Sequential(
            nn.Linear(pf_in, hidden),
            act_pf,
            nn.Linear(hidden, horizon),
        )

        self.w_logits: Optional[nn.Parameter] = None
        self.w_pol: Optional[nn.Parameter] = None
        self.ctx_bottleneck: Optional[nn.Sequential] = None

        if ablation != "wo_weather_ctx":
            if ablation != "wo_decoupled_bottleneck":
                act_ctx: nn.Module = nn.Identity() if ablation == "wo_nonlinearity" else nn.GELU()
                self.ctx_bottleneck = nn.Sequential(
                    nn.Linear(horizon, bn_hidden),
                    act_ctx,
                    nn.Linear(bn_hidden, horizon),
                )
            if ablation == "wo_polarity":
                self.w_logits = nn.Parameter(torch.zeros(1, w_ch, 1))
            elif ablation == "wo_learned_weights":
                pass
            else:
                self.w_pol = nn.Parameter(torch.full((1, w_ch, 1), 1.0 / float(w_ch)))

    def project_channels(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablation == "wo_ma25_decomp":
            assert self.channel_proj is not None
            return self.channel_proj(x.transpose(1, 2))
        assert self.channel_seasonal is not None and self.channel_trend is not None
        trend = moving_average(x)
        seasonal = x - trend
        return self.channel_seasonal(seasonal.transpose(1, 2)) + self.channel_trend(trend.transpose(1, 2))

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        proj = self.project_channels(history)
        power = proj[:, -1, :]
        f_proj = self.future_nwp(future.flatten(1))
        z_pf = torch.cat((power, f_proj), dim=-1)

        if self.ablation == "wo_weather_ctx":
            return self.core(z_pf) + self.pf_residual(z_pf)

        w_proj = proj[:, :-1, :]
        if self.ablation == "wo_polarity":
            assert self.w_logits is not None
            weights = torch.softmax(self.w_logits, dim=1)
            u = (weights * w_proj).sum(dim=1)
        elif self.ablation == "wo_learned_weights":
            u = w_proj.mean(dim=1)
        else:
            assert self.w_pol is not None
            u = (self.w_pol * w_proj).sum(dim=1)

        if self.ablation == "wo_decoupled_bottleneck":
            z_puf = torch.cat((power, u, f_proj), dim=-1)
            return self.core(z_pf) + self.pf_residual(z_puf)

        assert self.ctx_bottleneck is not None
        return self.core(z_pf) + self.pf_residual(z_pf) + self.ctx_bottleneck(u)


def count_params(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(
    history_channels: int,
    future_channels: int,
    lookback: int = LOOKBACK,
    horizon: int = HORIZON,
    hidden: int = HIDDEN,
    bn_hidden: int = BN_HIDDEN,
    ablation: str = "none",
    ma_kernel: int = 25,
) -> Dict[str, int]:
    """Exact single-sample MACs breakdown for DPFNet (unfolded training graph)."""
    w_ch = history_channels - 1
    if ablation == "wo_ma25_decomp":
        ma_macs = 0
        proj_macs = history_channels * lookback * horizon
    else:
        # Moving average 25-tap pooling over lookback steps across C channels
        ma_macs = history_channels * lookback * ma_kernel
        proj_macs = 2 * history_channels * lookback * horizon

    fut_macs = (future_channels * horizon) * horizon
    core_macs = (2 * horizon) * horizon
    pf_in = 3 * horizon if ablation == "wo_decoupled_bottleneck" else 2 * horizon
    pf_res_macs = pf_in * hidden + hidden * horizon

    if ablation == "wo_weather_ctx":
        pool_macs = 0
        ctx_macs = 0
    elif ablation == "wo_decoupled_bottleneck":
        pool_macs = w_ch * horizon
        ctx_macs = 0
    else:
        pool_macs = w_ch * horizon if ablation != "wo_learned_weights" else 0
        ctx_macs = horizon * bn_hidden + bn_hidden * horizon

    linear_macs = proj_macs + fut_macs + core_macs + pf_res_macs + pool_macs + ctx_macs
    total_macs = linear_macs + ma_macs
    return {
        "linear_macs": linear_macs,
        "ma25_macs": ma_macs,
        "total_macs": total_macs,
    }
