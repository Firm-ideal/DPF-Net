# -*- coding: utf-8 -*-
"""Exact inference-time affine folding forms for DPF-Net.

Provides:
  - build_ma_matrix: Explicit linear operator M for replicate-edge 25-tap moving average.
  - FoldedDPFNet1: Single-affine history projection (production-recommended).
  - FoldedDPFNet2Proj: Pre-pooled 2-projection history form (minimal theoretical MACs).
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from .model import DPFNet


def build_ma_matrix(lookback: int = 96, kernel: int = 25, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct the exact (lookback, lookback) linear operator M matching replicate-edge MA."""
    pad = (kernel - 1) // 2
    m = torch.zeros((lookback, lookback), dtype=dtype)
    inv_k = 1.0 / float(kernel)
    for i in range(lookback):
        for k in range(-pad, pad + 1):
            j = min(max(i + k, 0), lookback - 1)
            m[i, j] += inv_k
    return m


class FoldedDPFNet1(nn.Module):
    """Exact Form-1 folded inference graph: folds MA25 into a single (L -> H) linear map."""

    def __init__(self, src_model: DPFNet, ma_kernel: int = 25) -> None:
        super().__init__()
        if src_model.ablation != "none":
            raise ValueError("Affine folding requires main DPFNet (ablation='none').")
        assert src_model.channel_seasonal is not None and src_model.channel_trend is not None
        assert src_model.w_pol is not None and src_model.ctx_bottleneck is not None

        dev = src_model.channel_seasonal.weight.device
        dtype = src_model.channel_seasonal.weight.dtype
        m_mat = build_ma_matrix(src_model.lookback, ma_kernel, dtype=torch.float64).to(dev)
        eye = torch.eye(src_model.lookback, dtype=torch.float64, device=dev)

        a_s = src_model.channel_seasonal.weight.detach().to(torch.float64)
        b_s = src_model.channel_seasonal.bias.detach().to(torch.float64)
        a_t = src_model.channel_trend.weight.detach().to(torch.float64)
        b_t = src_model.channel_trend.bias.detach().to(torch.float64)

        folded_w = (a_s @ (eye - m_mat) + a_t @ m_mat).to(dtype)
        folded_b = (b_s + b_t).to(dtype)

        self.channel_folded = nn.Linear(src_model.lookback, src_model.horizon).to(device=dev, dtype=dtype)
        with torch.no_grad():
            self.channel_folded.weight.copy_(folded_w)
            self.channel_folded.bias.copy_(folded_b)

        self.future_nwp = copy.deepcopy(src_model.future_nwp)
        self.core = copy.deepcopy(src_model.core)
        self.w_pol = nn.Parameter(src_model.w_pol.detach().clone())
        self.pf_residual = copy.deepcopy(src_model.pf_residual)
        self.ctx_bottleneck = copy.deepcopy(src_model.ctx_bottleneck)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        proj = self.channel_folded(history.transpose(1, 2))
        power = proj[:, -1, :]
        u = (self.w_pol * proj[:, :-1, :]).sum(dim=1)
        f_proj = self.future_nwp(future.flatten(1))
        z_pf = torch.cat((power, f_proj), dim=-1)
        return self.core(z_pf) + self.pf_residual(z_pf) + self.ctx_bottleneck(u)


class FoldedDPFNet2Proj(nn.Module):
    """Exact Form-2 folded inference graph: pools weather channels first, reducing projection to 2 rows."""

    def __init__(self, src_model: DPFNet, ma_kernel: int = 25) -> None:
        super().__init__()
        f1 = FoldedDPFNet1(src_model, ma_kernel=ma_kernel)
        self.channel_folded = f1.channel_folded
        self.future_nwp = f1.future_nwp
        self.core = f1.core
        self.pf_residual = f1.pf_residual
        self.ctx_bottleneck = f1.ctx_bottleneck
        w_flat = f1.w_pol.detach().reshape(1, 1, -1)
        self.register_buffer("w_flat", w_flat)
        u_bias_delta = ((w_flat.sum() - 1.0) * f1.channel_folded.bias.detach()).unsqueeze(0)
        self.register_buffer("u_bias_delta", u_bias_delta)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        x_p = history[:, :, -1]
        x_w = (history[:, :, :-1] * self.w_flat).sum(dim=2)
        proj2 = self.channel_folded(torch.stack((x_p, x_w), dim=1))
        power = proj2[:, 0, :]
        u = proj2[:, 1, :] + self.u_bias_delta
        f_proj = self.future_nwp(future.flatten(1))
        z_pf = torch.cat((power, f_proj), dim=-1)
        return self.core(z_pf) + self.pf_residual(z_pf) + self.ctx_bottleneck(u)
