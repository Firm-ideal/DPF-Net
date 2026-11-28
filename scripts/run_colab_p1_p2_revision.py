# -*- coding: utf-8 -*-
"""Unified Colab NVIDIA L4 P1 + P2 Revision Runner for DPF-Net.

Covers all GPU / LightGBM P1 and P2 experiments cleanly in a single resumable run:
  Part 1 (P1): Full-Info Fair Baselines (13 stations)
               - full_shallow_mlp_matched (hidden=7, ~10.2k-10.3k params)
               - full_shallow_mlp_h64     (hidden=64, ~93k-94k params)
               - tide_h64                 (Nixtla TiDE hidden_size=64, ~92k params)
               - lightgbm                 (16 direct LGBMRegressors on tabular full-info)
  Part 2 (P1): Polarity Weights Extraction & Sign-vs-Scale Disentanglement (13 stations)
               - dpf_net_weights          (exact DPF-Net, saves w_pol across 3 seeds)
               - signed_fixed_l1          (unconstrained sign, fixed L1 norm w / ||w||_1)
  Part 3 (P1): Sensitivity Sweep (13 stations x 3 seeds = 164 jobs)
               - ma_k13, ma_k49, bn_h4, bn_h16
  Part 4 (P1): PVOD 96+16 vs 96+48 Window-Filtering Check (10 stations x 3 seeds)
               - dpf_net, tide(w=16) on PVOD_h16only
  Part 5 (P2): SolarDB 5-Station Expansion (pp7, pp8 + combined with pp1, pp3, pp6)
               - dpf_net, tide(w=16), tsmixerx(w=16), dlinear_exog, ridge, full_info_ridge, lightgbm, persistence_24h
  Part 6 (P2): Strictly Causal Cross-Season Multi-Origin Rolling Evaluation (roll1, roll2, roll3)
               - 6 full-year PVOD stations (01,02,04,06,07,08) + 3 SolarDB (pp1,pp3,pp6)
               - dpf_net, tide(w=16), tsmixerx(w=16), dlinear_exog, ridge, persistence_24h
  Part 7 (P1+P2): Same-GPU L4 BF16 Folding Latency Benchmark (unfolded, folded_1, folded_2proj)
               + full software/hardware environment manifest.

Follows all 7 rules in `.agents/rules/colab-l4-fast-training.md`.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import shutil
import statistics as st
import subprocess
import sys
import time
from types import SimpleNamespace
import types
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOOKBACK = 96
HORIZON = 16
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
CLIP = 1.0
SEEDS: Tuple[int, ...] = (2026, 2027, 2028)
LRS: Tuple[float, ...] = (0.0003, 0.0007)

MAIN_STATIONS: Dict[str, List[str]] = {
    "PVOD": [f"station{i:02d}" for i in range(10)],
    "SolarDB": ["pp1", "pp3", "pp6"],
}
ROLL_STATIONS: Dict[str, List[str]] = {
    "PVOD": ["station01", "station02", "station04", "station06", "station07", "station08"],
    "SolarDB": ["pp1", "pp3", "pp6"],
}
DEV_STATION: Dict[str, str] = {"PVOD": "station00", "SolarDB": "pp1"}
FUTURE_CH: Dict[str, int] = {"PVOD": 7, "SolarDB": 12}
HIST_CH: Dict[str, int] = {"PVOD": 14, "SolarDB": 13}

MAIN_LR: Dict[str, Dict[str, float]] = {
    "PVOD": {"dpf_net": 0.0007, "tide": 0.0007, "tsmixerx": 0.0007, "dlinear_exog": 0.0007},
    "SolarDB": {"dpf_net": 0.0003, "tide": 0.0003, "tsmixerx": 0.0003, "dlinear_exog": 0.0007},
}

EXPECTED_PARAMS: Dict[str, Dict[str, int]] = {
    "PVOD": {
        "dpf_net": 8885,
        "dpf_net_weights": 8885,
        "signed_fixed_l1": 8885,
        "ma_k13": 8885,
        "ma_k49": 8885,
        "bn_h4": 8753,
        "bn_h16": 9149,
        "full_shallow_mlp_matched": 10327,
        "full_shallow_mlp_h64": 94288,
        "tide": 21288,
        "tide_h64": 85704,
        "tsmixerx": 9073,
        "dlinear_exog": 4912,
    },
    "SolarDB": {
        "dpf_net": 10164,
        "dpf_net_weights": 10164,
        "signed_fixed_l1": 10164,
        "ma_k13": 10164,
        "ma_k49": 10164,
        "bn_h4": 10032,
        "bn_h16": 10428,
        "full_shallow_mlp_matched": 10215,
        "full_shallow_mlp_h64": 93264,
        "tide": 21360,
        "tide_h64": 85968,
        "tsmixerx": 9361,
        "dlinear_exog": 6192,
    },
}

ROLL_FOLDS: List[Tuple[str, float, float, float]] = [
    ("roll1", 0.35, 0.40, 0.50),
    ("roll2", 0.52, 0.60, 0.70),
    ("roll3", 0.67, 0.75, 0.85),
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_default_workers(requested: Optional[int]) -> int:
    if requested is not None:
        return max(1, requested)
    cpus = os.cpu_count() or 8
    return min(10, max(1, cpus - 2))


def install_runtime_shims() -> None:
    if not hasattr(torch, "func"):
        _tf = types.ModuleType("torch.func")
        _tf.vmap = lambda fn, *a, **kw: (lambda x: torch.stack([fn(x[i]) for i in range(x.shape[0])], dim=0))  # type: ignore[attr-defined]
        torch.func = _tf  # type: ignore[attr-defined]
        sys.modules["torch.func"] = _tf
    sys.modules.setdefault("seaborn", types.ModuleType("seaborn"))


# ==============================================================================
# Model Definitions
# ==============================================================================
def moving_average(x: torch.Tensor, kernel: int = 25) -> torch.Tensor:
    pad = (kernel - 1) // 2
    padded = torch.cat((x[:, :1].expand(-1, pad, -1), x, x[:, -1:].expand(-1, pad, -1)), dim=1)
    return F.avg_pool1d(padded.transpose(1, 2), kernel, stride=1).transpose(1, 2)


class DPFNetConfigurable(nn.Module):
    """Gate-free DPF-Net supporting sensitivity & polarity normalization variants."""

    def __init__(
        self,
        history_channels: int,
        future_channels: int,
        lookback: int = LOOKBACK,
        horizon: int = HORIZON,
        hidden: int = 64,
        bn_hidden: int = 8,
        ma_kernel: int = 25,
        signed_fixed_l1: bool = False,
    ) -> None:
        super().__init__()
        self.history_channels = history_channels
        self.future_channels = future_channels
        self.lookback = lookback
        self.horizon = horizon
        self.hidden = hidden
        self.bn_hidden = bn_hidden
        self.ma_kernel = ma_kernel
        self.signed_fixed_l1 = signed_fixed_l1

        w_ch = history_channels - 1
        self.channel_seasonal = nn.Linear(lookback, horizon)
        self.channel_trend = nn.Linear(lookback, horizon)
        self.future_nwp = nn.Linear(future_channels * horizon, horizon)
        self.core = nn.Linear(2 * horizon, horizon)
        self.w_pol = nn.Parameter(torch.full((1, w_ch, 1), 1.0 / float(w_ch)))
        self.pf_residual = nn.Sequential(
            nn.Linear(2 * horizon, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon),
        )
        self.ctx_bottleneck = nn.Sequential(
            nn.Linear(horizon, bn_hidden),
            nn.GELU(),
            nn.Linear(bn_hidden, horizon),
        )

    def effective_weights(self) -> torch.Tensor:
        if self.signed_fixed_l1:
            return self.w_pol / (self.w_pol.abs().sum(dim=1, keepdim=True) + 1e-8)
        return self.w_pol

    def _fuse_from_proj(self, proj: torch.Tensor, f_flat: torch.Tensor) -> torch.Tensor:
        power = proj[:, -1, :]
        w_proj = proj[:, :-1, :]
        f_proj = self.future_nwp(f_flat)
        z_pf = torch.cat((power, f_proj), dim=-1)
        u = (self.effective_weights() * w_proj).sum(dim=1)
        return self.core(z_pf) + self.pf_residual(z_pf) + self.ctx_bottleneck(u)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        trend = moving_average(history, kernel=self.ma_kernel)
        seasonal = history - trend
        proj = self.channel_seasonal(seasonal.transpose(1, 2)) + self.channel_trend(trend.transpose(1, 2))
        return self._fuse_from_proj(proj, future.flatten(1))

    def forward_precomputed(self, s_t: torch.Tensor, t_t: torch.Tensor, f_flat: torch.Tensor) -> torch.Tensor:
        proj = self.channel_seasonal(s_t) + self.channel_trend(t_t)
        return self._fuse_from_proj(proj, f_flat)


class FullShallowMLP(nn.Module):
    """Full-info 2-layer GELU MLP on all [vec(history); vec(future)]."""

    def __init__(self, history_channels: int, future_channels: int, hidden: int) -> None:
        super().__init__()
        in_dim = LOOKBACK * history_channels + HORIZON * future_channels
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, HORIZON),
        )

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        x = torch.cat((history.flatten(1), future.flatten(1)), dim=-1)
        return self.net(x)


class DLinearExog(nn.Module):
    def __init__(self, future_channels: int, lookback: int = LOOKBACK, horizon: int = HORIZON) -> None:
        super().__init__()
        self.seasonal = nn.Linear(lookback, horizon)
        self.trend = nn.Linear(lookback, horizon)
        self.future_nwp = nn.Linear(future_channels * horizon, horizon)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        p = history[:, :, -1:]
        tr = moving_average(p, kernel=25).squeeze(-1)
        se = p.squeeze(-1) - tr
        return self.seasonal(se) + self.trend(tr) + self.future_nwp(future.flatten(1))


class _PointLoss(nn.Module):
    outputsize_multiplier = 1


class _GraphBase(nn.Module):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.h = kwargs["h"]
        self.input_size = kwargs["input_size"]
        self.futr_exog_size = len(kwargs.get("futr_exog_list") or [])
        self.hist_exog_size = len(kwargs.get("hist_exog_list") or [])
        self.stat_exog_size = len(kwargs.get("stat_exog_list") or [])
        self.loss = kwargs["loss"]


def _source_graph(upstream_dir: Path, filename: str) -> Dict[str, Any]:
    path = upstream_dir / filename
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    ns: Dict[str, Any] = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "Optional": Optional,
        "BaseModel": _GraphBase,
        "MAE": _PointLoss,
    }
    exec(compile(tree, str(path), "exec"), ns)
    return ns


class _ExogenousWrapper(nn.Module):
    def __init__(self, upstream_dir: Path, name: str, hist_ch: int, fut_ch: int, width: int = 16) -> None:
        super().__init__()
        self.name = name
        self.future_channels = fut_ch
        ns = _source_graph(upstream_dir, f"{name}.py")
        klass = ns["TiDE" if name == "tide" else "TSMixerx"]
        cfg = (
            dict(
                hidden_size=width,
                decoder_output_dim=4,
                temporal_decoder_dim=16,
                temporal_width=2,
                dropout=0.1,
                layernorm=False,
                num_encoder_layers=1,
                num_decoder_layers=1,
            )
            if name == "tide"
            else dict(n_block=1, ff_dim=width, dropout=0.1, revin=False, n_series=1)
        )
        self.native = klass(
            h=HORIZON,
            input_size=LOOKBACK,
            futr_exog_list=[f"w{i}" for i in range(fut_ch)],
            hist_exog_list=[f"x{i}" for i in range(hist_ch - 1)],
            stat_exog_list=None,
            loss=_PointLoss(),
            **cfg,
        )

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        b = history.shape[0]
        cov = torch.cat((future.new_zeros(b, LOOKBACK, self.future_channels), future), 1)
        if self.name == "tide":
            batch = {
                "insample_y": history[:, :, -1:],
                "hist_exog": history[:, :, :-1],
                "futr_exog": cov,
                "stat_exog": history.new_empty(b, 0),
            }
        else:
            batch = {
                "insample_y": history[:, :, -1:],
                "hist_exog": history[:, :, :-1].transpose(1, 2).unsqueeze(-1),
                "futr_exog": cov.transpose(1, 2).unsqueeze(-1),
                "stat_exog": history.new_empty(1, 0),
            }
        return self.native(batch).squeeze(-1)


def _build_ma_matrix(lookback: int = 96, kernel: int = 25, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    pad = (kernel - 1) // 2
    m = torch.zeros((lookback, lookback), dtype=dtype)
    for i in range(lookback):
        for k in range(-pad, pad + 1):
            m[i, min(max(i + k, 0), lookback - 1)] += 1.0 / float(kernel)
    return m


class FoldedDPFNet1(nn.Module):
    def __init__(self, src_model: DPFNetConfigurable) -> None:
        super().__init__()
        dev = src_model.channel_seasonal.weight.device
        m_mat = _build_ma_matrix(src_model.lookback, src_model.ma_kernel, dtype=torch.float64).to(dev)
        eye = torch.eye(src_model.lookback, dtype=torch.float64, device=dev)
        a_s = src_model.channel_seasonal.weight.detach().to(torch.float64)
        b_s = src_model.channel_seasonal.bias.detach().to(torch.float64)
        a_t = src_model.channel_trend.weight.detach().to(torch.float64)
        b_t = src_model.channel_trend.bias.detach().to(torch.float64)
        folded_w = (a_s @ (eye - m_mat) + a_t @ m_mat).float()
        folded_b = (b_s + b_t).float()
        self.channel_folded = nn.Linear(src_model.lookback, src_model.horizon).to(dev)
        with torch.no_grad():
            self.channel_folded.weight.copy_(folded_w)
            self.channel_folded.bias.copy_(folded_b)
        self.future_nwp = src_model.future_nwp
        self.core = src_model.core
        self.w_pol = nn.Parameter(src_model.w_pol.detach().clone())
        self.pf_residual = src_model.pf_residual
        self.ctx_bottleneck = src_model.ctx_bottleneck

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        proj = self.channel_folded(history.transpose(1, 2))
        power = proj[:, -1, :]
        u = (self.w_pol * proj[:, :-1, :]).sum(dim=1)
        f_proj = self.future_nwp(future.flatten(1))
        z_pf = torch.cat((power, f_proj), dim=-1)
        return self.core(z_pf) + self.pf_residual(z_pf) + self.ctx_bottleneck(u)


class FoldedDPFNet2Proj(nn.Module):
    def __init__(self, src_model: DPFNetConfigurable) -> None:
        super().__init__()
        f1 = FoldedDPFNet1(src_model)
        self.channel_folded = f1.channel_folded
        self.future_nwp = f1.future_nwp
        self.core = f1.core
        self.pf_residual = f1.pf_residual
        self.ctx_bottleneck = f1.ctx_bottleneck
        w_flat = f1.w_pol.detach().reshape(1, 1, -1)
        self.register_buffer("w_flat", w_flat)
        u_bias_delta = (w_flat.sum() * f1.channel_folded.bias.detach() - f1.channel_folded.bias.detach()).unsqueeze(0)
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


def build_model_by_name(model_name: str, hist_ch: int, fut_ch: int, upstream_dir: Optional[Path] = None) -> nn.Module:
    if model_name in ("dpf_net", "dpf_net_weights"):
        return DPFNetConfigurable(hist_ch, fut_ch, bn_hidden=8, ma_kernel=25, signed_fixed_l1=False)
    if model_name == "signed_fixed_l1":
        return DPFNetConfigurable(hist_ch, fut_ch, bn_hidden=8, ma_kernel=25, signed_fixed_l1=True)
    if model_name == "ma_k13":
        return DPFNetConfigurable(hist_ch, fut_ch, bn_hidden=8, ma_kernel=13)
    if model_name == "ma_k49":
        return DPFNetConfigurable(hist_ch, fut_ch, bn_hidden=8, ma_kernel=49)
    if model_name == "bn_h4":
        return DPFNetConfigurable(hist_ch, fut_ch, bn_hidden=4, ma_kernel=25)
    if model_name == "bn_h16":
        return DPFNetConfigurable(hist_ch, fut_ch, bn_hidden=16, ma_kernel=25)
    if model_name == "full_shallow_mlp_matched":
        return FullShallowMLP(hist_ch, fut_ch, hidden=7)
    if model_name == "full_shallow_mlp_h64":
        return FullShallowMLP(hist_ch, fut_ch, hidden=64)
    if model_name == "dlinear_exog":
        return DLinearExog(fut_ch)
    if model_name == "tide":
        assert upstream_dir is not None
        return _ExogenousWrapper(upstream_dir, "tide", hist_ch, fut_ch, width=16)
    if model_name == "tide_h64":
        assert upstream_dir is not None
        return _ExogenousWrapper(upstream_dir, "tide", hist_ch, fut_ch, width=64)
    if model_name == "tsmixerx":
        assert upstream_dir is not None
        return _ExogenousWrapper(upstream_dir, "tsmixerx", hist_ch, fut_ch, width=16)
    raise ValueError(f"Unknown model: {model_name}")


def model_ma_kernel(model_name: str) -> Optional[int]:
    if model_name in ("dpf_net", "dpf_net_weights", "signed_fixed_l1", "bn_h4", "bn_h16"):
        return 25
    if model_name == "ma_k13":
        return 13
    if model_name == "ma_k49":
        return 49
    return None


# ==============================================================================
# Data Loading & Strictly Causal Rolling Splits
# ==============================================================================
def load_prepared_station(npz_path: Path, json_path: Path) -> Dict[str, Any]:
    meta = read_json(json_path)
    with np.load(npz_path, allow_pickle=False) as z:
        return {
            "history": z["history"].astype(np.float32),
            "future_16": z["future_16"].astype(np.float32),
            "origins": z["origins"].astype(np.int64),
            "times": z["times"].astype(np.int64),
            "raw_power": z["raw_power"].astype(np.float64),
            "split_train": z["split_train"].astype(np.int64),
            "split_val": z["split_val"].astype(np.int64),
            "split_test": z["split_test"].astype(np.int64),
            "meta": meta,
        }


def rebuild_causal_rolling_split(
    st_data: Dict[str, Any],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    hist_clean_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Re-build strictly causal rolling fold from existing prepared `.npz` without lookahead leakage."""
    meta = st_data["meta"]
    h_mean = np.asarray(meta["history_scaler"]["mean"], dtype=np.float64)
    h_std = np.asarray(meta["history_scaler"]["std"], dtype=np.float64)
    f_mean = np.asarray(meta["future_scalers"]["16"]["mean"], dtype=np.float64)
    f_std = np.asarray(meta["future_scalers"]["16"]["std"], dtype=np.float64)

    raw_h = st_data["history"].astype(np.float64) * h_std + h_mean
    raw_f = st_data["future_16"].astype(np.float64) * f_std + f_mean
    origins = st_data["origins"]
    times = st_data["times"]
    n = len(times)
    i_tr = int(n * train_frac)
    i_va = int(n * val_frac)
    i_te = int(n * test_frac)

    # Same window length constraint (origins + 48 <= hi for common benchmark parity; roll3 ends at 0.85n)
    split_train = np.flatnonzero((origins >= 0) & (origins + 48 <= i_tr))
    split_val = np.flatnonzero((origins >= i_tr) & (origins + 48 <= i_va))
    split_test = np.flatnonzero((origins >= i_va) & (origins + 48 <= i_te))
    assert len(split_train) >= 1000 and len(split_val) >= 100 and len(split_test) >= 100, (
        len(split_train), len(split_val), len(split_test)
    )

    valid_rows = hist_clean_mask if hist_clean_mask is not None else np.isfinite(raw_h).all(axis=1)
    clean_train_rows = valid_rows & (np.arange(n) < i_tr)
    tr_raw_h = raw_h[clean_train_rows]
    new_hm = tr_raw_h.mean(axis=0)
    new_hs = tr_raw_h.std(axis=0)
    new_hs[new_hs < 1e-6] = 1.0
    new_history = ((raw_h - new_hm) / new_hs).astype(np.float32)

    tr_raw_f = raw_f[split_train]
    new_fm = tr_raw_f.mean(axis=(0, 1))
    new_fs = tr_raw_f.std(axis=(0, 1))
    new_fs[new_fs < 1e-6] = 1.0
    new_future = ((raw_f - new_fm) / new_fs).astype(np.float32)
    assert np.isfinite(new_future).all()

    new_meta = dict(meta)
    new_meta["power_audit"] = dict(meta["power_audit"])
    new_meta["power_audit"]["training_mean"] = float(new_hm[-1])
    new_meta["power_audit"]["training_std"] = float(new_hs[-1])

    test_orgs = origins[split_test]
    t0_str = str(times[test_orgs[0]].astype("datetime64[m]"))
    t1_str = str(times[test_orgs[-1] + 15].astype("datetime64[m]"))

    return {
        "history": new_history,
        "future_16": new_future,
        "origins": origins,
        "times": times,
        "raw_power": st_data["raw_power"],
        "split_train": split_train,
        "split_val": split_val,
        "split_test": split_test,
        "meta": new_meta,
        "test_target_range": [t0_str, t1_str],
    }


def compute_full_metrics(
    pred_z: np.ndarray,
    tgt_z: np.ndarray,
    raw_power: np.ndarray,
    te_orgs: np.ndarray,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    steps = np.arange(HORIZON)
    err_z = pred_z.astype(np.float64) - tgt_z.astype(np.float64)
    mean_p = float(meta["power_audit"]["training_mean"])
    std_p = float(meta["power_audit"]["training_std"])
    tgt_raw = raw_power[te_orgs[:, None] + steps].astype(np.float64)
    pred_raw = pred_z.astype(np.float64) * std_p + mean_p
    err_raw = pred_raw - tgt_raw
    p24_raw = raw_power[te_orgs[:, None] - LOOKBACK + steps].astype(np.float64)
    rmse_raw = float(np.sqrt(np.mean(err_raw ** 2)))
    p24_rmse = float(np.sqrt(np.mean((p24_raw - tgt_raw) ** 2)))
    sst = float(np.sum((tgt_raw - tgt_raw.mean()) ** 2))

    # clip0
    pr_c0 = np.maximum(0.0, pred_raw)
    pz_c0 = (pr_c0 - mean_p) / std_p
    ez_c0 = pz_c0 - tgt_z.astype(np.float64)

    out: Dict[str, Any] = {
        "mse_z": float(np.mean(err_z ** 2)),
        "mae_z": float(np.mean(np.abs(err_z))),
        "clip0_mse_z": float(np.mean(ez_c0 ** 2)),
        "clip0_mae_z": float(np.mean(np.abs(ez_c0))),
        "r2": 1.0 - float(np.sum(err_raw ** 2)) / sst,
        "skill24_pct": 100.0 * (1.0 - rmse_raw / p24_rmse),
        "raw_rmse": rmse_raw,
        "raw_mae": float(np.mean(np.abs(err_raw))),
        "lead_mse_z": np.mean(err_z ** 2, axis=0).tolist(),
        "lead_mae_z": np.mean(np.abs(err_z), axis=0).tolist(),
    }
    cap = meta.get("power_audit", {}).get("capacity") or (meta.get("metadata") or {}).get("capacity")
    if cap is not None:
        c = float(cap)
        out["nrmse_pct"] = 100.0 * rmse_raw / c
        out["nmae_pct"] = 100.0 * out["raw_mae"] / c
    return out


# ==============================================================================
# Worker Cache & GPU Training Worker
# ==============================================================================
_WORKER_CACHE: Dict[Tuple[str, int], Dict[str, Any]] = {}


def _prepare_gpu_tensors(st_data: Dict[str, Any], ma_k: Optional[int], device: str = "cuda") -> Dict[str, Any]:
    history = st_data["history"]
    future = st_data["future_16"]
    origins = st_data["origins"]
    in_off = np.arange(-LOOKBACK, 0)
    out_off = np.arange(0, HORIZON)

    gpu_splits: Dict[str, Any] = {}
    with torch.no_grad():
        for s in ("train", "val", "test"):
            rows = st_data[f"split_{s}"]
            orgs = origins[rows]
            h_dev = torch.from_numpy(history[orgs[:, None] + in_off]).to(device)
            f_dev = torch.from_numpy(future[rows]).to(device)
            y_np = history[orgs[:, None] + out_off, -1].astype(np.float32)
            y_dev = torch.from_numpy(y_np).to(device)
            if ma_k is not None:
                tr = moving_average(h_dev, kernel=ma_k)
                se = h_dev - tr
                gpu_splits[s] = (
                    se.transpose(1, 2).contiguous(),
                    tr.transpose(1, 2).contiguous(),
                    f_dev.flatten(1).contiguous(),
                    y_dev,
                    orgs,
                    y_np,
                    h_dev[:16].clone(),
                    f_dev[:16].clone(),
                )
            else:
                gpu_splits[s] = (h_dev.contiguous(), f_dev.contiguous(), y_dev, orgs, y_np)

    return dict(
        splits=gpu_splits,
        meta=st_data["meta"],
        times=st_data["times"],
        raw_power=st_data["raw_power"],
        test_target_range=st_data.get("test_target_range"),
    )


def _get_station_tensors(spec: Dict[str, Any], ma_k: Optional[int]) -> Dict[str, Any]:
    # Cache key uses exact data tag + fold + ma_k so cross-part worker reuse is exact
    cache_id = f"{spec['dataset_tag']}|{spec['source']}|{spec['station']}|{spec.get('fold', 'main')}|{ma_k}"
    if cache_id in _WORKER_CACHE:
        return _WORKER_CACHE[cache_id]
    _WORKER_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    st_data = load_prepared_station(Path(spec["npz_path"]), Path(spec["json_path"]))
    if spec.get("fold") and spec["fold"] != "main":
        _, tf, vf, tef = next(f for f in ROLL_FOLDS if f[0] == spec["fold"])
        hmask = None
        if spec.get("clean_mask_path"):
            with np.load(Path(spec["clean_mask_path"]), allow_pickle=False) as zm:
                hmask = zm["hist_clean"].astype(bool)
        st_data = rebuild_causal_rolling_split(st_data, tf, vf, tef, hist_clean_mask=hmask)
    entry = _prepare_gpu_tensors(st_data, ma_k=ma_k, device="cuda")
    _WORKER_CACHE[cache_id] = entry
    return entry


def train_eval_gpu_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    install_runtime_shims()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    part = task["part"]
    source = task["source"]
    station = task["station"]
    model_name = task["model"]
    fold = task.get("fold", "main")
    lr = float(task["lr"])
    seed = int(task["seed"])
    drive_out = Path(task["drive_out"])
    local_out = Path(task["local_out"])
    upstream_dir = Path(task["upstream_dir"])

    ckpt_file = drive_out / "checkpoints" / f"{part}__{fold}__{source}__{station}__{model_name}__lr{lr:g}__seed{seed}.json"
    if ckpt_file.exists():
        rec = read_json(ckpt_file)
        if not rec.get("pred_relpath") or (local_out / rec["pred_relpath"]).exists():
            rec["resumed"] = True
            return rec

    t0 = time.perf_counter()
    ma_k = model_ma_kernel(model_name)
    st_data = _get_station_tensors(task, ma_k=ma_k)
    hc, fc = HIST_CH[source], FUTURE_CH[source]

    seed_everything(seed)
    model = build_model_by_name(model_name, hc, fc, upstream_dir=upstream_dir).to("cuda")
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_PARAMS[source][model_name], (source, model_name, n_params, EXPECTED_PARAMS[source][model_name])

    tr_t = st_data["splits"]["train"]
    va_t = st_data["splits"]["val"]
    te_t = st_data["splits"]["test"]

    if ma_k is not None:
        tr_s, tr_tr, tr_ff, tr_y, _, _, tr_h16, tr_f16 = tr_t
        va_s, va_tr, va_ff, va_y, _, _, _, _ = va_t
        te_s, te_tr, te_ff, _, te_orgs, tgt_z, _, _ = te_t
        n_tr, n_va = tr_s.shape[0], va_s.shape[0]
        if station == DEV_STATION[source] and seed == 2026:
            model.eval()
            with torch.no_grad():
                ref = model(tr_h16, tr_f16)
                fast = model.forward_precomputed(tr_s[:16], tr_tr[:16], tr_ff[:16])
                diff = float((ref - fast).abs().max().item())
                assert diff < 1e-6, (model_name, diff)
    else:
        tr_h, tr_f, tr_y, _, _ = tr_t
        va_h, va_f, va_y, _, _ = va_t
        te_h, te_f, _, te_orgs, tgt_z = te_t
        n_tr, n_va = tr_h.shape[0], va_h.shape[0]

    gen = torch.Generator().manual_seed(seed)
    try:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0, fused=True)
    except TypeError:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    loss_fn = nn.MSELoss()

    best_val, best_epoch, bad_epochs = float("inf"), 0, 0
    best_state = None

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).to("cuda", non_blocking=True)
        if ma_k is not None:
            s_ep, t_ep, f_ep, y_ep = tr_s[perm], tr_tr[perm], tr_ff[perm], tr_y[perm]
            for start in range(0, n_tr, BATCH):
                end = start + BATCH
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.forward_precomputed(s_ep[start:end], t_ep[start:end], f_ep[start:end])
                loss = loss_fn(pred.float(), y_ep[start:end].float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()
        else:
            h_ep, f_ep, y_ep = tr_h[perm], tr_f[perm], tr_y[perm]
            for start in range(0, n_tr, BATCH):
                end = start + BATCH
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(h_ep[start:end], f_ep[start:end])
                loss = loss_fn(pred.float(), y_ep[start:end].float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()

        model.eval()
        with torch.no_grad():
            va_sum = 0.0
            for start in range(0, n_va, 2048):
                end = min(start + 2048, n_va)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if ma_k is not None:
                        vp = model.forward_precomputed(va_s[start:end], va_tr[start:end], va_ff[start:end])
                    else:
                        vp = model(va_h[start:end], va_f[start:end])
                va_sum += float(loss_fn(vp.float(), va_y[start:end].float())) * (end - start)
            va_mse = va_sum / n_va

        if va_mse < best_val:
            best_val, best_epoch, bad_epochs = va_mse, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        if bad_epochs >= PATIENCE:
            break

    assert best_state is not None
    run_dir = local_out / "runs" / part / fold / source / station / model_name / f"lr{lr:g}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    torch.save({"model": best_state, "epoch": best_epoch, "best_val": best_val}, best_path)

    model.load_state_dict({k: v.to("cuda") for k, v in best_state.items()})
    model.eval()
    preds = []
    n_te = te_orgs.shape[0]
    with torch.no_grad():
        for start in range(0, n_te, 2048):
            end = min(start + 2048, n_te)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if ma_k is not None:
                    p_out = model.forward_precomputed(te_s[start:end], te_tr[start:end], te_ff[start:end])
                else:
                    p_out = model(te_h[start:end], te_f[start:end])
            preds.append(p_out.float().cpu().numpy())
    pred_arr = np.concatenate(preds, axis=0).astype(np.float32)

    steps = np.arange(HORIZON)
    tgt_times = st_data["times"][te_orgs[:, None] + steps]
    pred_path = run_dir / "test_predictions.npz"
    np.savez_compressed(pred_path, prediction=pred_arr, target=tgt_z, origins=te_orgs, target_times=tgt_times)

    metrics = compute_full_metrics(pred_arr, tgt_z, st_data["raw_power"], te_orgs, st_data["meta"])
    rec: Dict[str, Any] = {
        "part": part,
        "fold": fold,
        "job": {"source": source, "station": station, "model": model_name, "horizon": HORIZON, "lr": lr, "seed": seed},
        "params": n_params,
        "best_val_mse": best_val,
        "best_epoch": best_epoch,
        "elapsed_sec": time.perf_counter() - t0,
        "best_sha256": sha256(best_path),
        "predictions_sha256": sha256(pred_path),
        "pred_relpath": str(pred_path.relative_to(local_out)),
        "test_target_range": st_data.get("test_target_range"),
        "resumed": False,
        **metrics,
    }
    if model_name in ("dpf_net_weights", "signed_fixed_l1"):
        assert isinstance(model, DPFNetConfigurable)
        rec["w_pol"] = model.w_pol.detach().cpu().squeeze().tolist()
        rec["w_effective"] = model.effective_weights().detach().cpu().squeeze().tolist()

    atomic_json(run_dir / "test_metrics.json", rec)
    atomic_json(ckpt_file, rec)
    return rec


# ==============================================================================
# LightGBM + Classical Baselines Helper (CPU/Multicore)
# ==============================================================================
def ensure_lightgbm() -> Any:
    try:
        import lightgbm as lgb  # type: ignore
        return lgb
    except ImportError:
        print("Installing lightgbm...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm"])
        import lightgbm as lgb  # type: ignore
        return lgb


def build_lgbm_features(history: np.ndarray, future16: np.ndarray, rows: np.ndarray, origins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    orgs = origins[rows]
    in_off = np.arange(-LOOKBACK, 0)
    out_off = np.arange(0, HORIZON)
    h_win = history[orgs[:, None] + in_off, :]  # (N, 96, C)
    p_all = h_win[:, :, -1]  # (N, 96)
    wx = h_win[:, :, :-1]  # (N, 96, C-1)
    wx_last = wx[:, -1, :]
    wx_mean = wx.mean(axis=1)
    wx_std = wx.std(axis=1)
    wx_diff4h = wx[:, -16:, :].mean(axis=1) - wx[:, -32:-16, :].mean(axis=1)
    f_flat = future16[rows].reshape(len(rows), -1)
    x = np.hstack([p_all, wx_last, wx_mean, wx_std, wx_diff4h, f_flat]).astype(np.float32)
    y = history[orgs[:, None] + out_off, -1].astype(np.float32)
    return x, y


def run_lightgbm_station(
    lgb: Any,
    part: str,
    source: str,
    station: str,
    npz_path: Path,
    json_path: Path,
    local_out: Path,
    drive_out: Path,
) -> Dict[str, Any]:
    ckpt_file = drive_out / "checkpoints" / f"{part}__lgb__{source}__{station}.json"
    if ckpt_file.exists():
        rec = read_json(ckpt_file)
        if not rec.get("pred_relpath") or (local_out / rec["pred_relpath"]).exists():
            rec["resumed"] = True
            return rec

    t0 = time.perf_counter()
    st_data = load_prepared_station(npz_path, json_path)
    x_tr, y_tr = build_lgbm_features(st_data["history"], st_data["future_16"], st_data["split_train"], st_data["origins"])
    x_va, y_va = build_lgbm_features(st_data["history"], st_data["future_16"], st_data["split_val"], st_data["origins"])
    x_te, y_te = build_lgbm_features(st_data["history"], st_data["future_16"], st_data["split_test"], st_data["origins"])
    te_orgs = st_data["origins"][st_data["split_test"]]

    preds = np.zeros_like(y_te, dtype=np.float32)
    best_iters: List[int] = []
    n_jobs = max(1, (os.cpu_count() or 8) - 1)
    for h in range(HORIZON):
        clf = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            random_state=2026 + h,
            n_jobs=n_jobs,
            verbose=-1,
        )
        clf.fit(
            x_tr,
            y_tr[:, h],
            eval_set=[(x_va, y_va[:, h])],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        preds[:, h] = clf.predict(x_te).astype(np.float32)
        best_iters.append(int(getattr(clf, "best_iteration_", 0) or clf.n_estimators))

    steps = np.arange(HORIZON)
    tgt_times = st_data["times"][te_orgs[:, None] + steps]
    run_dir = local_out / "runs" / part / "main" / source / station / "lightgbm" / "seed2026"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "test_predictions.npz"
    np.savez_compressed(pred_path, prediction=preds, target=y_te, origins=te_orgs, target_times=tgt_times)

    metrics = compute_full_metrics(preds, y_te, st_data["raw_power"], te_orgs, st_data["meta"])
    rec = {
        "part": part,
        "fold": "main",
        "job": {"source": source, "station": station, "model": "lightgbm", "horizon": HORIZON, "lr": None, "seed": 2026},
        "n_features": int(x_tr.shape[1]),
        "best_iters_mean": float(st.mean(best_iters)),
        "elapsed_sec": time.perf_counter() - t0,
        "pred_relpath": str(pred_path.relative_to(local_out)),
        "resumed": False,
        **metrics,
    }
    atomic_json(ckpt_file, rec)
    return rec


def eval_closed_form_ridge_and_p24(
    st_data: Dict[str, Any],
    full_info: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    history = st_data["history"]
    future16 = st_data["future_16"]
    origins = st_data["origins"]
    tr, va, te = st_data["split_train"], st_data["split_val"], st_data["split_test"]
    steps_in = np.arange(-LOOKBACK, 0)
    steps_out = np.arange(0, HORIZON)

    def make_xy(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        orgs = origins[rows]
        if full_info:
            hx = history[orgs[:, None] + steps_in, :].reshape(len(rows), -1).astype(np.float64)
        else:
            hx = history[orgs[:, None] + steps_in, -1].astype(np.float64)
        fw = future16[rows].reshape(len(rows), -1).astype(np.float64)
        return np.hstack([hx, fw]), history[orgs[:, None] + steps_out, -1].astype(np.float64)

    x_tr, y_tr = make_xy(tr)
    x_va, y_va = make_xy(va)
    x_te, y_te = make_xy(te)
    xm, ym = x_tr.mean(0, keepdims=True), y_tr.mean(0, keepdims=True)
    xc, yc = x_tr - xm, y_tr - ym
    xtx, xty = xc.T @ xc, xc.T @ yc
    eye = np.eye(xtx.shape[0], dtype=np.float64)

    alphas = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 1e5, 1e6) if full_info else (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
    best_val, best_w, best_a = float("inf"), None, 1.0
    for a in alphas:
        w = np.linalg.solve(xtx + a * eye, xty)
        vm = float(np.mean(((x_va - xm) @ w + ym - y_va) ** 2))
        if vm < best_val:
            best_val, best_w, best_a = vm, w, a
    assert best_w is not None
    pred_ridge = (x_te - xm) @ best_w + ym
    te_orgs = origins[te]
    m_ridge = compute_full_metrics(pred_ridge, y_te, st_data["raw_power"], te_orgs, st_data["meta"])
    m_ridge["alpha"] = float(best_a)
    m_ridge["params"] = int((x_tr.shape[1] + 1) * HORIZON)

    pred_p24 = history[te_orgs[:, None] - LOOKBACK + steps_out, -1].astype(np.float64)
    m_p24 = compute_full_metrics(pred_p24, y_te, st_data["raw_power"], te_orgs, st_data["meta"])
    m_p24["params"] = 0
    return m_ridge, m_p24


# ==============================================================================
# Runner Helpers & Aggregation
# ==============================================================================
def run_gpu_batch(tasks: List[Dict[str, Any]], workers: int, label: str) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    print(f"\n=== {label}: {len(tasks)} GPU jobs (workers={workers}) ===", flush=True)
    ctx = mp.get_context("spawn")
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futs = [pool.submit(train_eval_gpu_worker, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            jb = r["job"]
            tag = "RESUME" if r.get("resumed") else f"{r['elapsed_sec']:.1f}s"
            if idx <= 10 or idx == len(tasks) or idx % 10 == 0 or not r.get("resumed"):
                print(
                    f"  [{idx:3d}/{len(tasks)}] {r['fold']:5s} {jb['source']:7s} {jb['station']:9s} "
                    f"{jb['model']:23s} lr={jb['lr']:g} s={jb['seed']} ep={r['best_epoch']:2d} mse={r['mse_z']:.6f} ({tag})",
                    flush=True,
                )
    return results


def make_task(
    part: str,
    dataset_tag: str,
    npz_path: Path,
    json_path: Path,
    source: str,
    station: str,
    model_name: str,
    lr: float,
    seed: int,
    local_out: Path,
    drive_out: Path,
    upstream_dir: Path,
    fold: str = "main",
    clean_mask_path: Optional[Path] = None,
) -> Dict[str, Any]:
    return {
        "part": part,
        "dataset_tag": dataset_tag,
        "npz_path": str(npz_path),
        "json_path": str(json_path),
        "source": source,
        "station": station,
        "model": model_name,
        "lr": float(lr),
        "seed": int(seed),
        "local_out": str(local_out),
        "drive_out": str(drive_out),
        "upstream_dir": str(upstream_dir),
        "fold": fold,
        "clean_mask_path": str(clean_mask_path) if clean_mask_path is not None else None,
    }


def select_lr_and_run_stage2(
    part: str,
    models: Tuple[str, ...],
    dataset_tag: str,
    data_dir: Path,
    local_out: Path,
    drive_out: Path,
    upstream_dir: Path,
    workers_fn: Any,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    dev_tasks: List[Dict[str, Any]] = []
    for m in models:
        for src in ("PVOD", "SolarDB"):
            stn = DEV_STATION[src]
            for lr in LRS:
                dev_tasks.append(
                    make_task(
                        part, dataset_tag, data_dir / src / f"{stn}.npz", data_dir / src / f"{stn}.json",
                        src, stn, m, lr, 2026, local_out, drive_out, upstream_dir,
                    )
                )
    dev_res = run_gpu_batch(dev_tasks, min(workers_fn(models[0]), len(dev_tasks)), f"{part} Stage 1 Dev LR Search")
    dev_map = {(r["job"]["source"], r["job"]["model"], r["job"]["lr"]): r for r in dev_res}

    lr_sel: Dict[str, Any] = {"PVOD": {}, "SolarDB": {}}
    records: List[Dict[str, Any]] = []
    rem_tasks: List[Dict[str, Any]] = []
    for src in ("PVOD", "SolarDB"):
        for m in models:
            v3 = dev_map[(src, m, 0.0003)]["best_val_mse"]
            v7 = dev_map[(src, m, 0.0007)]["best_val_mse"]
            sel = 0.0003 if v3 <= v7 else 0.0007
            lr_sel[src][m] = {"selected_lr": sel, "val_mse_0003": v3, "val_mse_0007": v7}
            print(f"  LR_SEL {src:7s} {m:24s} -> {sel:g} (0.0003={v3:.6f}, 0.0007={v7:.6f})", flush=True)
            for stn in MAIN_STATIONS[src]:
                for seed in SEEDS:
                    if stn == DEV_STATION[src] and seed == 2026:
                        records.append(dev_map[(src, m, sel)])
                    else:
                        rem_tasks.append(
                            make_task(
                                part, dataset_tag, data_dir / src / f"{stn}.npz", data_dir / src / f"{stn}.json",
                                src, stn, m, sel, seed, local_out, drive_out, upstream_dir,
                            )
                        )
    # Run rem_tasks grouped by model capacity if needed
    heavy = [t for t in rem_tasks if t["model"] in ("tide_h64", "full_shallow_mlp_h64")]
    light = [t for t in rem_tasks if t["model"] not in ("tide_h64", "full_shallow_mlp_h64")]
    if light:
        records.extend(run_gpu_batch(light, workers_fn("light"), f"{part} Stage 2 Light"))
    if heavy:
        records.extend(run_gpu_batch(heavy, workers_fn("tide_h64"), f"{part} Stage 2 Heavy"))
    return lr_sel, records


def macro_stats(recs: List[Dict[str, Any]], source: str, model: str, fold: str = "main", stations: Optional[List[str]] = None) -> Dict[str, Any]:
    sub = [r for r in recs if r["job"]["source"] == source and r["job"]["model"] == model and r.get("fold", "main") == fold]
    if stations is not None:
        sset = set(stations)
        sub = [r for r in sub if r["job"]["station"] in sset]
    by_seed_mse = [st.mean(r["mse_z"] for r in sub if r["job"]["seed"] == s) for s in SEEDS]
    by_seed_mae = [st.mean(r["mae_z"] for r in sub if r["job"]["seed"] == s) for s in SEEDS]
    return {
        "source": source,
        "model": model,
        "fold": fold,
        "params": sub[0]["params"],
        "lr": sub[0]["job"]["lr"],
        "mse_z": float(st.mean(by_seed_mse)),
        "mse_seed_sd": float(st.stdev(by_seed_mse)),
        "mae_z": float(st.mean(by_seed_mae)),
        "mae_seed_sd": float(st.stdev(by_seed_mae)),
        "r2": float(st.mean(r["r2"] for r in sub)),
        "skill24_pct": float(st.mean(r["skill24_pct"] for r in sub)),
        "clip0_mse_z": float(st.mean(r["clip0_mse_z"] for r in sub)),
        "clip0_mae_z": float(st.mean(r["clip0_mae_z"] for r in sub)),
    }


# ==============================================================================
# Part 7: Same-GPU L4 BF16 Folding Latency Benchmark
# ==============================================================================
def benchmark_folding_gpu() -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n=== Part 7: Folding BF16 GPU Latency Benchmark on {gpu_name} ===", flush=True)
    records: List[Dict[str, Any]] = []
    for src in ("PVOD", "SolarDB"):
        hc, fc = HIST_CH[src], FUTURE_CH[src]
        torch.manual_seed(2026)
        raw_m = DPFNetConfigurable(hc, fc).cuda().eval()
        with torch.no_grad():
            raw_m.w_pol.uniform_(-0.5, 0.5)
        f1_m = FoldedDPFNet1(raw_m).cuda().eval()
        f2_m = FoldedDPFNet2Proj(raw_m).cuda().eval()

        hx_chk = torch.randn(64, LOOKBACK, hc, device="cuda", dtype=torch.float32)
        fx_chk = torch.randn(64, HORIZON, fc, device="cuda", dtype=torch.float32)
        with torch.no_grad():
            y0 = raw_m(hx_chk, fx_chk)
            y1 = f1_m(hx_chk, fx_chk)
            y2 = f2_m(hx_chk, fx_chk)
            d1_f32 = float((y0 - y1).abs().max().item())
            d2_f32 = float((y0 - y2).abs().max().item())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d1_bf16 = float((raw_m(hx_chk, fx_chk) - f1_m(hx_chk, fx_chk)).abs().max().item())
                d2_bf16 = float((raw_m(hx_chk, fx_chk) - f2_m(hx_chk, fx_chk)).abs().max().item())
        assert d1_f32 < 1e-4 and d2_f32 < 1e-4, (src, d1_f32, d2_f32)

        for variant_name, mod in (("dpf_net_unfolded", raw_m), ("dpf_net_folded_1", f1_m), ("dpf_net_folded_2proj", f2_m)):
            entry: Dict[str, Any] = {
                "source": src,
                "variant": variant_name,
                "fp32_max_diff": 0.0 if variant_name == "dpf_net_unfolded" else (d1_f32 if variant_name == "dpf_net_folded_1" else d2_f32),
                "bf16_max_diff": 0.0 if variant_name == "dpf_net_unfolded" else (d1_bf16 if variant_name == "dpf_net_folded_1" else d2_bf16),
            }
            for batch in (1, 64):
                hx = torch.randn(batch, LOOKBACK, hc, device="cuda", dtype=torch.float32)
                fx = torch.randn(batch, HORIZON, fc, device="cuda", dtype=torch.float32)
                torch.cuda.reset_peak_memory_stats()
                med_b, p95_b = [], []
                with torch.no_grad():
                    for _ in range(3):
                        for _ in range(20):
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                _ = mod(hx, fx)
                        torch.cuda.synchronize()
                        ts = []
                        for _ in range(100):
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                _ = mod(hx, fx)
                            torch.cuda.synchronize()
                            ts.append((time.perf_counter() - t0) * 1000.0)
                        ts.sort()
                        med_b.append(st.median(ts))
                        p95_b.append(ts[int(0.95 * len(ts))])
                med_ms = float(st.median(med_b))
                entry[f"b{batch}_med_ms"] = med_ms
                entry[f"b{batch}_p95_ms"] = float(st.median(p95_b))
                entry[f"b{batch}_throughput_sps"] = float(batch / (med_ms / 1000.0))
                entry[f"b{batch}_peak_mem_mb"] = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
            records.append(entry)
            print(f"  {src:7s} {variant_name:20s} | B1={entry['b1_med_ms']:.4f}ms | B64={entry['b64_med_ms']:.4f}ms ({entry['b64_throughput_sps']:,.1f} sps)", flush=True)
    return {"gpu_name": gpu_name, "dtype": "bfloat16", "allow_tf32": False, "records": records}


# ==============================================================================
# Local SSD Staging + Preflight
# ==============================================================================
def ensure_local_zip(zip_path: Path, local_zip: Path, extract_dir: Path, sentinel_glob: str) -> Path:
    if extract_dir.exists() and list(extract_dir.rglob(sentinel_glob)):
        return extract_dir
    extract_dir.mkdir(parents=True, exist_ok=True)
    if not local_zip.exists() or local_zip.stat().st_size != zip_path.stat().st_size:
        print(f"Copying {zip_path} -> {local_zip}", flush=True)
        shutil.copy2(zip_path, local_zip)
    print(f"Unzipping {local_zip} -> {extract_dir}", flush=True)
    with zipfile.ZipFile(local_zip, "r") as zf:
        zf.extractall(extract_dir)
    assert list(extract_dir.rglob(sentinel_glob)), f"Missing {sentinel_glob} in {extract_dir}"
    return extract_dir


def preflight_verify(local_root: Path) -> None:
    install_runtime_shims()
    main_prep = local_root / "outputs/a_group_benchmark_20261101/prepared"
    upstream_dir = local_root / "work/b_group_benchmark_20261029/upstream"
    extra_zip = local_root / "dpf_net_clean/prepared_p1_p2_extra.zip"

    # Fallback if called inside Colab unzipped dirs
    if not upstream_dir.exists():
        matches = list(local_root.rglob("upstream/tide.py"))
        assert matches, f"Cannot find upstream/tide.py under {local_root}"
        upstream_dir = matches[0].parent
    if not main_prep.exists():
        matches = list(local_root.rglob("PVOD/station00.json"))
        assert matches, f"Cannot find PVOD/station00.json under {local_root}"
        main_prep = matches[0].parent.parent

    torch.manual_seed(0)
    all_build_models = (
        "dpf_net", "signed_fixed_l1", "ma_k13", "ma_k49", "bn_h4", "bn_h16",
        "full_shallow_mlp_matched", "full_shallow_mlp_h64", "tide", "tide_h64", "tsmixerx", "dlinear_exog",
    )
    for src in ("PVOD", "SolarDB"):
        hc, fc = HIST_CH[src], FUTURE_CH[src]
        hx = torch.randn(4, LOOKBACK, hc, requires_grad=True)
        fx = torch.randn(4, HORIZON, fc, requires_grad=True)
        for m in all_build_models:
            mod = build_model_by_name(m, hc, fc, upstream_dir=upstream_dir)
            np_cnt = sum(p.numel() for p in mod.parameters())
            assert np_cnt == EXPECTED_PARAMS[src][m], (src, m, np_cnt, EXPECTED_PARAMS[src][m])
            out = mod(hx, fx)
            assert out.shape == (4, HORIZON) and torch.isfinite(out).all(), (src, m)
            (out ** 2).mean().backward()
            mk = model_ma_kernel(m)
            if mk is not None:
                mod.eval()
                with torch.no_grad():
                    tr = moving_average(hx.detach(), kernel=mk)
                    se = hx.detach() - tr
                    fast = mod.forward_precomputed(se.transpose(1, 2).contiguous(), tr.transpose(1, 2).contiguous(), fx.detach().flatten(1).contiguous())
                    diff = float((mod(hx.detach(), fx.detach()) - fast).abs().max().item())
                    assert diff < 1e-6, (src, m, diff)
            if m == "dpf_net":
                mod.eval()
                with torch.no_grad():
                    y0 = mod(hx.detach(), fx.detach())
                    y1 = FoldedDPFNet1(mod)(hx.detach(), fx.detach())  # type: ignore[arg-type]
                    y2 = FoldedDPFNet2Proj(mod)(hx.detach(), fx.detach())  # type: ignore[arg-type]
                    assert float((y0 - y1).abs().max().item()) < 1e-4
                    assert float((y0 - y2).abs().max().item()) < 1e-4

    # Verify rolling split un-standardize / re-standardize parity & causal chronology on real stations
    assert extra_zip.exists(), f"Missing {extra_zip}"
    with zipfile.ZipFile(extra_zip, "r") as zf:
        znames = set(zf.namelist())
        for stn in ("pp7", "pp8"):
            assert f"SolarDB_extra/{stn}.npz" in znames and f"SolarDB_extra/{stn}.json" in znames
        for stn in ("pp1", "pp3", "pp6"):
            assert f"SolarDB_clean_masks/{stn}.npz" in znames
        for i in range(10):
            assert f"PVOD_h16only/station{i:02d}.npz" in znames

        for src in ("PVOD", "SolarDB"):
            for stn in ROLL_STATIONS[src]:
                sd = load_prepared_station(main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json")
                meta = sd["meta"]
                hm = np.asarray(meta["history_scaler"]["mean"], dtype=np.float64)
                hs = np.asarray(meta["history_scaler"]["std"], dtype=np.float64)
                raw_h = sd["history"].astype(np.float64) * hs + hm
                hmask = None
                if src == "SolarDB":
                    with zf.open(f"SolarDB_clean_masks/{stn}.npz") as fp:
                        with np.load(fp, allow_pickle=False) as zm:
                            hmask = zm["hist_clean"].astype(bool)
                    valid_rows = hmask
                else:
                    valid_rows = np.isfinite(raw_h).all(axis=1)
                clean_tr = valid_rows & (np.arange(len(raw_h)) < int(meta["train_end"]))
                rec_m = raw_h[clean_tr].mean(0)
                rec_s = raw_h[clean_tr].std(0)
                assert np.max(np.abs(rec_m - hm) / np.maximum(hs, 1e-6)) < 1e-5, (src, stn)
                assert np.max(np.abs(rec_s - hs) / np.maximum(hs, 1e-6)) < 1e-5, (src, stn)
                for fn, tf, vf, tef in ROLL_FOLDS:
                    rd = rebuild_causal_rolling_split(sd, tf, vf, tef, hist_clean_mask=hmask)
                    assert rd["origins"][rd["split_train"][-1]] + 47 < rd["origins"][rd["split_val"][0]]
                    assert rd["origins"][rd["split_val"][-1]] + 47 < rd["origins"][rd["split_test"][0]]

    # Check real LightGBM feature extraction, _prepare_gpu_tensors slice parity, and Ridge on station00 & pp1
    for src, stn in (("PVOD", "station00"), ("SolarDB", "pp1")):
        sd = load_prepared_station(main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json")
        x_te, y_te = build_lgbm_features(sd["history"], sd["future_16"], sd["split_test"], sd["origins"])
        assert np.isfinite(x_te).all() and np.isfinite(y_te).all() and len(x_te) == len(sd["split_test"])
        if stn == "station00":
            pt = _prepare_gpu_tensors(sd, ma_k=25, device="cpu")
            tr_s, tr_tr, tr_ff, _, _, _, tr_h16, tr_f16 = pt["splits"]["train"]
            dpf_m = build_model_by_name("dpf_net", HIST_CH[src], FUTURE_CH[src]).eval()
            with torch.no_grad():
                ref16 = dpf_m(tr_h16, tr_f16)
                fast16 = dpf_m.forward_precomputed(tr_s[:16], tr_tr[:16], tr_ff[:16])
                assert float((ref16 - fast16).abs().max().item()) < 1e-6
            m_fr, m_p24 = eval_closed_form_ridge_and_p24(sd, full_info=True)
            assert np.isfinite(m_fr["mse_z"]) and np.isfinite(m_p24["mse_z"])

    print("Preflight PASSED: all 12 model builders (exact params + <1e-6 precompute + folding), _prepare_gpu_tensors slice parity, rolling splits (<1e-5 norm parity), LightGBM/Ridge, and extra zip verified.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-zip", type=Path, default=None)
    parser.add_argument("--extra-zip", type=Path, default=None)
    parser.add_argument("--drive-out", type=Path, default=None)
    parser.add_argument("--local-root", type=Path, default=Path("/content/prepared_local"))
    parser.add_argument("--extra-local-root", type=Path, default=Path("/content/prepared_extra_local"))
    parser.add_argument("--local-out", type=Path, default=Path("/content/out_local/outputs_dpf_p1_p2"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--parts", type=str, default="all", help="Comma-separated parts 1..7 or 'all'")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--verify-local-root", type=Path, default=None)
    args = parser.parse_args()

    if args.preflight_only:
        assert args.verify_local_root is not None, "--verify-local-root required for --preflight-only"
        preflight_verify(args.verify_local_root)
        return 0

    if args.bundle_zip is None or args.extra_zip is None or args.drive_out is None:
        parser.error("--bundle-zip, --extra-zip, and --drive-out are required")

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need CUDA BF16 GPU"
    install_runtime_shims()
    workers = resolve_default_workers(args.workers)
    wanted = set(range(1, 8)) if args.parts == "all" else {int(x.strip()) for x in args.parts.split(",") if x.strip()}

    t_all = time.perf_counter()
    main_root = ensure_local_zip(args.bundle_zip, Path("/content/bundle_local.zip"), args.local_root, "PVOD/station00.json")
    extra_root = ensure_local_zip(args.extra_zip, Path("/content/extra_local.zip"), args.extra_local_root, "SolarDB_extra/pp7.npz")
    main_prep = next(main_root.rglob("PVOD/station00.json")).parent.parent
    upstream_dir = next(main_root.rglob("upstream/tide.py")).parent
    solar_extra = next(extra_root.rglob("SolarDB_extra/pp7.npz")).parent
    solar_masks = next(extra_root.rglob("SolarDB_clean_masks/pp1.npz")).parent
    pvod_h16 = next(extra_root.rglob("PVOD_h16only/station00.npz")).parent

    args.local_out.mkdir(parents=True, exist_ok=True)
    args.drive_out.mkdir(parents=True, exist_ok=True)

    def workers_for(m_tag: str) -> int:
        if m_tag in ("tide_h64", "full_shallow_mlp_h64"):
            return min(8, workers)
        return workers

    all_lr_sel: Dict[str, Any] = {}
    all_records: List[Dict[str, Any]] = []
    lgbm_records: List[Dict[str, Any]] = []
    p5_classical: List[Dict[str, Any]] = []
    p6_classical: List[Dict[str, Any]] = []
    gpu_folding: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Part 1: Full-Info Fair Baselines (13 stations)
    # ------------------------------------------------------------------
    if 1 in wanted:
        p1_lr, p1_recs = select_lr_and_run_stage2(
            "part1_fullinfo",
            ("full_shallow_mlp_matched", "full_shallow_mlp_h64", "tide_h64"),
            "main",
            main_prep,
            args.local_out,
            args.drive_out,
            upstream_dir,
            workers_for,
        )
        all_lr_sel["part1_fullinfo"] = p1_lr
        all_records.extend(p1_recs)

        lgb = ensure_lightgbm()
        print("\n=== Part 1 LightGBM (13 stations x 16 direct horizon regressors) ===", flush=True)
        for src in ("PVOD", "SolarDB"):
            for stn in MAIN_STATIONS[src]:
                r = run_lightgbm_station(
                    lgb, "part1_lgb", src, stn,
                    main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json",
                    args.local_out, args.drive_out,
                )
                lgbm_records.append(r)
                print(f"  LGB {src:7s} {stn:9s} | MSE={r['mse_z']:.6f} MAE={r['mae_z']:.6f} ({r['elapsed_sec']:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # Part 2: Polarity Weights Extraction & Sign-vs-Scale Disentanglement
    # ------------------------------------------------------------------
    if 2 in wanted:
        p2w_tasks = [
            make_task(
                "part2_weights", "main", main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json",
                src, stn, "dpf_net_weights", MAIN_LR[src]["dpf_net"], seed,
                args.local_out, args.drive_out, upstream_dir,
            )
            for src in ("PVOD", "SolarDB")
            for stn in MAIN_STATIONS[src]
            for seed in SEEDS
        ]
        p2w_res = run_gpu_batch(p2w_tasks, workers, "Part 2a DPF-Net Weights Extraction (39 jobs)")
        all_records.extend(p2w_res)

        p2s_lr, p2s_recs = select_lr_and_run_stage2(
            "part2_signed_l1", ("signed_fixed_l1",), "main", main_prep,
            args.local_out, args.drive_out, upstream_dir, workers_for,
        )
        all_lr_sel["part2_signed_l1"] = p2s_lr
        all_records.extend(p2s_recs)

    # ------------------------------------------------------------------
    # Part 3: Full 13-Station x 3-Seed Sensitivity Sweep (MA13/49, BN4/16)
    # ------------------------------------------------------------------
    if 3 in wanted:
        p3_lr, p3_recs = select_lr_and_run_stage2(
            "part3_sensitivity", ("ma_k13", "ma_k49", "bn_h4", "bn_h16"), "main", main_prep,
            args.local_out, args.drive_out, upstream_dir, workers_for,
        )
        all_lr_sel["part3_sensitivity"] = p3_lr
        all_records.extend(p3_recs)

    # ------------------------------------------------------------------
    # Part 4: PVOD 96+16 vs 96+48 Window-Filtering Check (60 jobs)
    # ------------------------------------------------------------------
    if 4 in wanted:
        p4_tasks = [
            make_task(
                "part4_pvod_h16", "pvod_h16", pvod_h16 / f"{stn}.npz", pvod_h16 / f"{stn}.json",
                "PVOD", stn, m, MAIN_LR["PVOD"][m], seed, args.local_out, args.drive_out, upstream_dir,
            )
            for m in ("dpf_net", "tide")
            for stn in MAIN_STATIONS["PVOD"]
            for seed in SEEDS
        ]
        all_records.extend(run_gpu_batch(p4_tasks, workers, "Part 4 PVOD 96+16 Window Check (60 jobs)"))

    # ------------------------------------------------------------------
    # Part 5: P2 SolarDB 5-Station Expansion (pp7, pp8)
    # ------------------------------------------------------------------
    if 5 in wanted:
        p5_tasks = [
            make_task(
                "part5_solar5", "solar_extra", solar_extra / f"{stn}.npz", solar_extra / f"{stn}.json",
                "SolarDB", stn, m, MAIN_LR["SolarDB"][m], seed, args.local_out, args.drive_out, upstream_dir,
            )
            for stn in ("pp7", "pp8")
            for m in ("dpf_net", "tide", "tsmixerx", "dlinear_exog")
            for seed in SEEDS
        ]
        all_records.extend(run_gpu_batch(p5_tasks, workers, "Part 5 SolarDB pp7/pp8 Expansion (24 jobs)"))

        lgb = ensure_lightgbm()
        for stn in ("pp7", "pp8"):
            npz_p, json_p = solar_extra / f"{stn}.npz", solar_extra / f"{stn}.json"
            sd = load_prepared_station(npz_p, json_p)
            m_ridge, m_p24 = eval_closed_form_ridge_and_p24(sd, full_info=False)
            m_fridge, _ = eval_closed_form_ridge_and_p24(sd, full_info=True)
            p5_classical.append({"station": stn, "ridge": m_ridge, "full_info_ridge": m_fridge, "persistence_24h": m_p24})
            lgb_r = run_lightgbm_station(lgb, "part5_solar5_lgb", "SolarDB", stn, npz_p, json_p, args.local_out, args.drive_out)
            lgbm_records.append(lgb_r)

    # ------------------------------------------------------------------
    # Part 6: P2 Strictly Causal Cross-Season Rolling Evaluation
    # ------------------------------------------------------------------
    if 6 in wanted:
        p6_tasks: List[Dict[str, Any]] = []
        for fn, tf, vf, tef in ROLL_FOLDS:
            for src in ("PVOD", "SolarDB"):
                for stn in ROLL_STATIONS[src]:
                    mask_p = (solar_masks / f"{stn}.npz") if src == "SolarDB" else None
                    hmask = None
                    if mask_p is not None:
                        with np.load(mask_p, allow_pickle=False) as zm:
                            hmask = zm["hist_clean"].astype(bool)
                    sd = rebuild_causal_rolling_split(
                        load_prepared_station(main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json"),
                        tf, vf, tef, hist_clean_mask=hmask,
                    )
                    m_ridge, m_p24 = eval_closed_form_ridge_and_p24(sd, full_info=False)
                    p6_classical.append(
                        {
                            "fold": fn,
                            "source": src,
                            "station": stn,
                            "test_target_range": sd["test_target_range"],
                            "ridge": m_ridge,
                            "persistence_24h": m_p24,
                        }
                    )
                    for m in ("dpf_net", "tide", "tsmixerx", "dlinear_exog"):
                        for seed in SEEDS:
                            p6_tasks.append(
                                make_task(
                                    "part6_rolling", "main", main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json",
                                    src, stn, m, MAIN_LR[src][m], seed, args.local_out, args.drive_out, upstream_dir,
                                    fold=fn, clean_mask_path=mask_p,
                                )
                            )
        all_records.extend(run_gpu_batch(p6_tasks, workers, "Part 6 Causal Cross-Season Rolling (324 jobs)"))

    # ------------------------------------------------------------------
    # Part 7: Same-GPU L4 Folding Benchmark & Environment Manifest
    # ------------------------------------------------------------------
    if 7 in wanted:
        gpu_folding = benchmark_folding_gpu()

    try:
        import lightgbm as _lgb  # type: ignore
        lgb_ver = _lgb.__version__
    except ImportError:
        lgb_ver = "not_installed"

    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0),
        "numpy_version": np.__version__,
        "lightgbm_version": lgb_ver,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "workers": workers,
        "total_wall_seconds": time.perf_counter() - t_all,
    }

    summary_rows: List[Dict[str, Any]] = []
    for part_name, ms in (
        ("part1_fullinfo", ("full_shallow_mlp_matched", "full_shallow_mlp_h64", "tide_h64")),
        ("part2_weights", ("dpf_net_weights",)),
        ("part2_signed_l1", ("signed_fixed_l1",)),
        ("part3_sensitivity", ("ma_k13", "ma_k49", "bn_h4", "bn_h16")),
    ):
        pr = [r for r in all_records if r["part"] == part_name]
        if pr:
            for m in ms:
                for src in ("PVOD", "SolarDB"):
                    summary_rows.append({"part": part_name, **macro_stats(pr, src, m)})

    p4_r = [r for r in all_records if r["part"] == "part4_pvod_h16"]
    if p4_r:
        for m in ("dpf_net", "tide"):
            summary_rows.append({"part": "part4_pvod_h16", **macro_stats(p4_r, "PVOD", m)})

    p5_r = [r for r in all_records if r["part"] == "part5_solar5"]
    if p5_r:
        for m in ("dpf_net", "tide", "tsmixerx", "dlinear_exog"):
            summary_rows.append({"part": "part5_solar5", **macro_stats(p5_r, "SolarDB", m, stations=["pp7", "pp8"])})

    p6_r = [r for r in all_records if r["part"] == "part6_rolling"]
    if p6_r:
        for fn, _, _, _ in ROLL_FOLDS:
            for src in ("PVOD", "SolarDB"):
                for m in ("dpf_net", "tide", "tsmixerx", "dlinear_exog"):
                    summary_rows.append({"part": "part6_rolling", **macro_stats(p6_r, src, m, fold=fn)})

    # Build readable REPORT.md
    lines = [
        "# DPF-Net P1 + P2 Revision Experiments Report (Colab L4)",
        "",
        f"- Wall time: **{env_info['total_wall_seconds']:.1f}s** (`workers={workers}`)",
        f"- GPU: `{env_info['gpu_name']}` | PyTorch `{env_info['torch_version']}` | CUDA `{env_info['cuda_version']}` | LightGBM `{lgb_ver}`",
        "",
        "## Neural Summary",
        "",
        "| Part | Fold | Source | Model | Params | LR | MSE_z ± SD | MAE_z ± SD |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for s in summary_rows:
        lines.append(
            f"| {s['part']} | {s['fold']} | {s['source']} | {s['model']} | {s['params']:,} | {s['lr']:g} | "
            f"{s['mse_z']:.6f} ± {s['mse_seed_sd']:.6f} | {s['mae_z']:.6f} ± {s['mae_seed_sd']:.6f} |"
        )
    if lgbm_records:
        lines.extend(["", "## LightGBM Summary", "", "| Part | Source | MSE_z | MAE_z | Mean Iters |", "|---|---|---:|---:|---:|"])
        for part_n, ss_map in (("part1_lgb", MAIN_STATIONS), ("part5_solar5_lgb", {"SolarDB": ["pp7", "pp8"]})):
            for src, sts in ss_map.items():
                sub = [r for r in lgbm_records if r["part"] == part_n and r["job"]["source"] == src]
                if sub:
                    lines.append(
                        f"| {part_n} | {src} ({len(sub)} stns) | {st.mean(r['mse_z'] for r in sub):.6f} | "
                        f"{st.mean(r['mae_z'] for r in sub):.6f} | {st.mean(r['best_iters_mean'] for r in sub):.1f} |"
                    )
    report_md = "\n".join(lines) + "\n"

    atomic_json(args.local_out / "lr_selection.json", all_lr_sel)
    atomic_json(args.local_out / "test_results.json", {"records": all_records})
    atomic_json(args.local_out / "lgbm_results.json", {"records": lgbm_records})
    atomic_json(args.local_out / "p5_classical.json", {"records": p5_classical})
    atomic_json(args.local_out / "p6_classical.json", {"records": p6_classical})
    atomic_json(args.local_out / "gpu_folding_l4.json", gpu_folding)
    atomic_json(args.local_out / "env_info.json", env_info)
    atomic_json(args.local_out / "summary_p1_p2.json", {"records": summary_rows})
    atomic_json(
        args.local_out / "verification.json",
        {
            "passed": True,
            "neural_runs": len(all_records),
            "lgbm_runs": len(lgbm_records),
            "env": env_info,
        },
    )
    (args.local_out / "REPORT.md").write_text(report_md, encoding="utf-8")

    local_zip = args.local_out.parent / "outputs_dpf_p1_p2_light.zip"
    zip_cnt = 0
    with zipfile.ZipFile(local_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(args.local_out.rglob("*")):
            if p.is_file() and (p.suffix in (".json", ".npz") or p.name == "REPORT.md"):
                zf.write(p, p.relative_to(args.local_out))
                zip_cnt += 1

    for fn in ("lr_selection.json", "test_results.json", "lgbm_results.json", "p5_classical.json", "p6_classical.json",
               "gpu_folding_l4.json", "env_info.json", "summary_p1_p2.json", "verification.json", "REPORT.md"):
        shutil.copy2(args.local_out / fn, args.drive_out / fn)
    drive_zip = args.drive_out / "outputs_dpf_p1_p2_light.zip"
    shutil.copy2(local_zip, drive_zip)

    print("\n" + report_md, flush=True)
    print(f"Archived {zip_cnt} files -> {drive_zip} ({drive_zip.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    print(f"DONE ALL IN {env_info['total_wall_seconds']:.1f}s -> {args.drive_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
