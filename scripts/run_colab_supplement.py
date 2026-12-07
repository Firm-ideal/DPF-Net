# -*- coding: utf-8 -*-
"""Self-Contained Colab NVIDIA L4 Supplement Runner:
  Part A (Task 4b + Task 7b):
    - Re-run main DPF-Net, TiDE(h=16), and LightGBM across all 13 main stations x 3 seeds,
      saving BOTH validation & test predictions in /content/out_supplement_local.
    - Compute horizon-wise (h=1..16) daytime Split Conformal Prediction intervals (80% & 90%):
      PICP(%), PINAW(%), nWinkler(%) in float64 (PVOD 9 cap-ok excl. station04; SolarDB 3 stns).
    - Zero-retraining future-NWP perturbation test on trained DPF-Net & TiDE(h=16):
      Gaussian noise sigma in {0.1, 0.2, 0.3} & temporal phase shifts in {-2, -1, +1, +2} steps.
  Part B (Task 7a):
    - PVOD No-LMD (pure NWP, C=8, F=7; slicing cols [0..6, 13]) comparison:
      DPF-Net vs TiDE(h=16) across all 10 PVOD stations x 3 seeds (with Stage-1 dev LR search
      on station00 seed 2026 in {0.0003, 0.0007} + 3-day calendar-block 95% CI).

Follows all 7 rules in `.agents/rules/colab-l4-fast-training.md`:
  1. Local SSD staging of bundle zip (skips if already unpacked).
  2. Local high-speed output + atomic `.tmp -> replace` JSON checkpoints to Google Drive + final Drive archive.
  3. Precomputed MA25 trend/seasonal & future flatten on GPU with FP32 equivalence assertion (<1e-6).
  4. Epoch-level contiguous slice shuffling + Adam(fused=True) + allow_tf32=False + BF16/FP32 loss.
  5. Spawn multiprocessing (`min(10, cpu_count-2)` default, `--workers` override), `torch.set_num_threads(1)`.
  6. Standalone `.py` file launched with `python3 -u`.
  7. Exact equivalence to main experiment protocol.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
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
_EPOCH_ORDINAL = 719163

MAIN_STATIONS: Dict[str, List[str]] = {
    "PVOD": [f"station{i:02d}" for i in range(10)],
    "SolarDB": ["pp1", "pp3", "pp6"],
}
DEV_STATION: Dict[str, str] = {"PVOD": "station00", "SolarDB": "pp1"}
FUTURE_CH: Dict[str, int] = {"PVOD": 7, "SolarDB": 12}
HIST_CH: Dict[str, int] = {"PVOD": 14, "SolarDB": 13}
MAIN_LR: Dict[str, Dict[str, float]] = {
    "PVOD": {"dpf_net": 0.0007, "tide": 0.0007},
    "SolarDB": {"dpf_net": 0.0003, "tide": 0.0003},
}
PVOD_CAP_MW: Dict[str, float] = {
    "station00": 6.6,
    "station01": 20.0,
    "station02": 17.0,
    "station03": 20.0,
    "station04": 20.0,  # excluded from capacity-normalized macro (max/cap = 1.338x > 1.05x)
    "station05": 35.0,
    "station06": 15.0,
    "station07": 20.0,
    "station08": 20.0,
    "station09": 20.0,
}
PVOD_CAP_OK: List[str] = [f"station{i:02d}" for i in range(10) if i != 4]
PVOD_NOLMD_COLS: List[int] = [0, 1, 2, 3, 4, 5, 6, 13]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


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
# Solar Elevation & Daytime Mask (Exact Parity with stratified_eval.py)
# ==============================================================================
def _last_sunday(y: int, month: int) -> dt.date:
    d = dt.date(y, month, 31)
    while d.weekday() != 6:
        d -= dt.timedelta(days=1)
    return d


def berlin_utc_minutes(local_min: np.ndarray) -> np.ndarray:
    arr = np.asarray(local_min, dtype=np.int64)
    orig_shape = arr.shape
    flat = arr.ravel()
    days = flat // 1440
    ordinals = days + _EPOCH_ORDINAL
    moday = np.mod(flat, 1440)
    years = (days.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970).astype(np.int64)
    starts, ends = {}, {}
    for y in np.unique(years):
        starts[int(y)] = _last_sunday(int(y), 3).toordinal()
        ends[int(y)] = _last_sunday(int(y), 10).toordinal()
    start_arr = np.array([starts[int(y)] for y in years], dtype=np.int64)
    end_arr = np.array([ends[int(y)] for y in years], dtype=np.int64)
    in_cest = (ordinals > start_arr) | ((ordinals == start_arr) & (moday >= 120))
    before_end = (ordinals < end_arr) | ((ordinals == end_arr) & (moday < 180))
    off = np.where(in_cest & before_end, 120, 60)
    return (flat - off).reshape(orig_shape)


def solar_elevation_deg(utc_min: np.ndarray, lat: float, lon: float) -> np.ndarray:
    utc_min = np.asarray(utc_min, dtype=np.float64)
    jd = utc_min / 1440.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0
    L0 = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360.0)
    M = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    Mr = np.radians(M)
    C = (
        np.sin(Mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2 * Mr) * (0.019993 - 0.000101 * jc)
        + np.sin(3 * Mr) * 0.000289
    )
    omega = 125.04 - 1934.136 * jc
    app_long = L0 + C - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    secs = 21.448 - jc * (46.8150 + jc * (0.00059 - jc * 0.001813))
    e_obl = 23.0 + (26.0 + secs / 60.0) / 60.0 + 0.00256 * np.cos(np.radians(omega))
    decl = np.degrees(np.arcsin(np.sin(np.radians(e_obl)) * np.sin(np.radians(app_long))))
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    y = np.tan(np.radians(e_obl / 2.0)) ** 2
    eqt = 4.0 * np.degrees(
        y * np.sin(2 * np.radians(L0))
        - 2 * ecc * np.sin(Mr)
        + 4 * ecc * y * np.sin(Mr) * np.cos(2 * np.radians(L0))
        - 0.5 * y * y * np.sin(4 * np.radians(L0))
        - 1.25 * ecc * ecc * np.sin(2 * Mr)
    )
    tst = np.mod(utc_min, 1440.0) + eqt + 4.0 * lon
    ha = tst / 4.0 - 180.0
    latr, decr, har = np.radians(lat), np.radians(decl), np.radians(ha)
    cosz = np.sin(latr) * np.sin(decr) + np.cos(latr) * np.cos(decr) * np.cos(har)
    return 90.0 - np.degrees(np.arccos(np.clip(cosz, -1.0, 1.0)))


def station_capacity(src: str, stn: str, meta: Dict[str, Any]) -> float:
    if src == "PVOD":
        return PVOD_CAP_MW[stn]
    return float(meta["metadata"]["capacity"])


def step_day_mask_for(src: str, st_data: Dict[str, Any], rows: np.ndarray) -> np.ndarray:
    steps_out = np.arange(HORIZON)
    if src == "PVOD":
        fs = st_data["meta"]["future_scalers"]["16"]
        irr = st_data["future_16"][rows, :, 0].astype(np.float64) * np.float64(fs["std"][0]) + np.float64(fs["mean"][0])
        return irr > 5.0
    orgs = st_data["origins"][rows]
    utc_steps = berlin_utc_minutes(st_data["times"][orgs[:, None] + steps_out]).astype(np.float64)
    lat = float(st_data["meta"]["metadata"]["pos_lat"])
    lon = float(st_data["meta"]["metadata"]["pos_long"])
    return solar_elevation_deg(utc_steps.ravel(), lat, lon).reshape(utc_steps.shape) > 0.0


# ==============================================================================
# Models
# ==============================================================================
def moving_average(x: torch.Tensor, kernel: int = 25) -> torch.Tensor:
    pad = (kernel - 1) // 2
    padded = torch.cat((x[:, :1].expand(-1, pad, -1), x, x[:, -1:].expand(-1, pad, -1)), dim=1)
    return F.avg_pool1d(padded.transpose(1, 2), kernel, stride=1).transpose(1, 2)


class DPFNetConfigurable(nn.Module):
    def __init__(self, history_channels: int, future_channels: int, lookback: int = LOOKBACK, horizon: int = HORIZON) -> None:
        super().__init__()
        self.history_channels = history_channels
        self.future_channels = future_channels
        self.lookback = lookback
        self.horizon = horizon
        self.ma_kernel = 25
        w_ch = history_channels - 1
        self.channel_seasonal = nn.Linear(lookback, horizon)
        self.channel_trend = nn.Linear(lookback, horizon)
        self.future_nwp = nn.Linear(future_channels * horizon, horizon)
        self.core = nn.Linear(2 * horizon, horizon)
        self.w_pol = nn.Parameter(torch.full((1, w_ch, 1), 1.0 / float(w_ch)))
        self.pf_residual = nn.Sequential(
            nn.Linear(2 * horizon, 64),
            nn.GELU(),
            nn.Linear(64, horizon),
        )
        self.ctx_bottleneck = nn.Sequential(
            nn.Linear(horizon, 8),
            nn.GELU(),
            nn.Linear(8, horizon),
        )

    def _fuse_from_proj(self, proj: torch.Tensor, f_flat: torch.Tensor) -> torch.Tensor:
        power = proj[:, -1, :]
        w_proj = proj[:, :-1, :]
        f_proj = self.future_nwp(f_flat)
        z_pf = torch.cat((power, f_proj), dim=-1)
        u = (self.w_pol * w_proj).sum(dim=1)
        return self.core(z_pf) + self.pf_residual(z_pf) + self.ctx_bottleneck(u)

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        trend = moving_average(history, kernel=self.ma_kernel)
        seasonal = history - trend
        proj = self.channel_seasonal(seasonal.transpose(1, 2)) + self.channel_trend(trend.transpose(1, 2))
        return self._fuse_from_proj(proj, future.flatten(1))

    def forward_precomputed(self, s_t: torch.Tensor, t_t: torch.Tensor, f_flat: torch.Tensor) -> torch.Tensor:
        proj = self.channel_seasonal(s_t) + self.channel_trend(t_t)
        return self._fuse_from_proj(proj, f_flat)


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


class _TiDEWrapper(nn.Module):
    def __init__(self, upstream_dir: Path, hist_ch: int, fut_ch: int, width: int = 16) -> None:
        super().__init__()
        self.future_channels = fut_ch
        ns = _source_graph(upstream_dir, "tide.py")
        self.native = ns["TiDE"](
            h=HORIZON,
            input_size=LOOKBACK,
            futr_exog_list=[f"w{i}" for i in range(fut_ch)],
            hist_exog_list=[f"x{i}" for i in range(hist_ch - 1)],
            stat_exog_list=None,
            loss=_PointLoss(),
            hidden_size=width,
            decoder_output_dim=4,
            temporal_decoder_dim=16,
            temporal_width=2,
            dropout=0.1,
            layernorm=False,
            num_encoder_layers=1,
            num_decoder_layers=1,
        )

    def forward(self, history: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        b = history.shape[0]
        cov = torch.cat((future.new_zeros(b, LOOKBACK, self.future_channels), future), 1)
        batch = {
            "insample_y": history[:, :, -1:],
            "hist_exog": history[:, :, :-1],
            "futr_exog": cov,
            "stat_exog": history.new_empty(b, 0),
        }
        return self.native(batch).squeeze(-1)


def build_model(model_name: str, hist_ch: int, fut_ch: int, upstream_dir: Path) -> nn.Module:
    if model_name == "dpf_net":
        return DPFNetConfigurable(hist_ch, fut_ch)
    if model_name == "tide":
        return _TiDEWrapper(upstream_dir, hist_ch, fut_ch, width=16)
    raise ValueError(model_name)


# ==============================================================================
# Data Loading & Metrics
# ==============================================================================
def load_prepared_station(npz_path: Path, json_path: Path, hist_cols: Optional[List[int]] = None) -> Dict[str, Any]:
    meta = read_json(json_path)
    with np.load(npz_path, allow_pickle=False) as z:
        hist = z["history"].astype(np.float32)
        if hist_cols is not None:
            hist = np.ascontiguousarray(hist[:, hist_cols])
        return {
            "history": hist,
            "future_16": z["future_16"].astype(np.float32),
            "origins": z["origins"].astype(np.int64),
            "times": z["times"].astype(np.int64),
            "raw_power": z["raw_power"].astype(np.float64),
            "split_train": z["split_train"].astype(np.int64),
            "split_val": z["split_val"].astype(np.int64),
            "split_test": z["split_test"].astype(np.int64),
            "meta": meta,
        }


def compute_full_metrics(
    pred_z: np.ndarray,
    tgt_z: np.ndarray,
    raw_power: np.ndarray,
    te_orgs: np.ndarray,
    meta: Dict[str, Any],
    src: str,
    stn: str,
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

    pr_c0 = np.maximum(0.0, pred_raw)
    pz_c0 = (pr_c0 - mean_p) / std_p
    ez_c0 = pz_c0 - tgt_z.astype(np.float64)

    cap = station_capacity(src, stn, meta)
    return {
        "mse_z": float(np.mean(err_z ** 2)),
        "mae_z": float(np.mean(np.abs(err_z))),
        "clip0_mse_z": float(np.mean(ez_c0 ** 2)),
        "clip0_mae_z": float(np.mean(np.abs(ez_c0))),
        "r2": 1.0 - float(np.sum(err_raw ** 2)) / sst,
        "skill24_pct": 100.0 * (1.0 - rmse_raw / p24_rmse),
        "nrmse_pct": 100.0 * rmse_raw / cap,
        "nmae_pct": 100.0 * float(np.mean(np.abs(err_raw))) / cap,
    }


def perturb_future_tensor(f_te: torch.Tensor, kind: str, seed: int) -> torch.Tensor:
    if kind.startswith("gauss_"):
        sigma = float(kind.split("_")[1])
        g = torch.Generator(device=f_te.device).manual_seed(9000 + seed)
        noise = torch.randn(f_te.shape, generator=g, device=f_te.device, dtype=torch.float32) * sigma
        return f_te + noise
    if kind.startswith("shift_"):
        delta = int(kind.split("_")[1])
        out = f_te.clone()
        if delta > 0:
            out[:, delta:, :] = f_te[:, :-delta, :]
            out[:, :delta, :] = f_te[:, :1, :].expand(-1, delta, -1)
        elif delta < 0:
            k = -delta
            out[:, :-k, :] = f_te[:, k:, :]
            out[:, -k:, :] = f_te[:, -1:, :].expand(-1, k, -1)
        return out
    raise ValueError(kind)


# ==============================================================================
# GPU Worker
# ==============================================================================
_WORKER_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_station_gpu(spec: Dict[str, Any], use_ma: bool) -> Dict[str, Any]:
    hist_cols = spec.get("hist_cols")
    col_tag = "all" if hist_cols is None else f"nolmd_{len(hist_cols)}"
    cid = f"{spec['part']}|{spec['source']}|{spec['station']}|{col_tag}|{use_ma}"
    if cid in _WORKER_CACHE:
        return _WORKER_CACHE[cid]
    _WORKER_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    st_data = load_prepared_station(Path(spec["npz_path"]), Path(spec["json_path"]), hist_cols=hist_cols)
    in_off = np.arange(-LOOKBACK, 0)
    out_off = np.arange(0, HORIZON)
    splits: Dict[str, Any] = {}
    with torch.no_grad():
        for s in ("train", "val", "test"):
            rows = st_data[f"split_{s}"]
            orgs = st_data["origins"][rows]
            h_dev = torch.from_numpy(st_data["history"][orgs[:, None] + in_off]).to("cuda")
            f_dev = torch.from_numpy(st_data["future_16"][rows]).to("cuda")
            y_np = st_data["history"][orgs[:, None] + out_off, -1].astype(np.float32)
            y_dev = torch.from_numpy(y_np).to("cuda")
            if use_ma:
                tr = moving_average(h_dev, kernel=25)
                se = h_dev - tr
                splits[s] = (
                    se.transpose(1, 2).contiguous(),
                    tr.transpose(1, 2).contiguous(),
                    f_dev,
                    y_dev,
                    orgs,
                    y_np,
                    h_dev[:16].clone(),
                )
            else:
                splits[s] = (h_dev.contiguous(), f_dev.contiguous(), y_dev, orgs, y_np)

    entry = dict(splits=splits, meta=st_data["meta"], times=st_data["times"], raw_power=st_data["raw_power"])
    _WORKER_CACHE[cid] = entry
    return entry


def train_eval_supplement_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    install_runtime_shims()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    part = task["part"]
    src = task["source"]
    stn = task["station"]
    m_name = task["model"]
    lr = float(task["lr"])
    seed = int(task["seed"])
    hist_cols = task.get("hist_cols")
    run_perturb = bool(task.get("run_perturb", False))
    drive_out = Path(task["drive_out"])
    local_out = Path(task["local_out"])
    upstream_dir = Path(task["upstream_dir"])

    ckpt_file = drive_out / "checkpoints" / f"{part}__{src}__{stn}__{m_name}__lr{lr:g}__seed{seed}.json"
    if ckpt_file.exists():
        rec = read_json(ckpt_file)
        vp = local_out / rec["val_pred_relpath"]
        tp = local_out / rec["test_pred_relpath"]
        if vp.exists() and tp.exists():
            rec["resumed"] = True
            return rec

    t0 = time.perf_counter()
    use_ma = m_name == "dpf_net"
    st_gpu = _get_station_gpu(task, use_ma=use_ma)
    hc = len(hist_cols) if hist_cols is not None else HIST_CH[src]
    fc = FUTURE_CH[src]

    seed_everything(seed)
    model = build_model(m_name, hc, fc, upstream_dir).to("cuda")
    n_params = sum(p.numel() for p in model.parameters())

    tr_t = st_gpu["splits"]["train"]
    va_t = st_gpu["splits"]["val"]
    te_t = st_gpu["splits"]["test"]

    if use_ma:
        tr_s, tr_tr, tr_f, tr_y, _, _, tr_h16 = tr_t
        va_s, va_tr, va_f, va_y, va_orgs, va_tgt_z, _ = va_t
        te_s, te_tr, te_f, _, te_orgs, te_tgt_z, _ = te_t
        n_tr, n_va = tr_s.shape[0], va_s.shape[0]
        if stn == DEV_STATION[src] and seed == 2026:
            model.eval()
            with torch.no_grad():
                ref = model(tr_h16, tr_f[:16])
                fast = model.forward_precomputed(tr_s[:16], tr_tr[:16], tr_f[:16].flatten(1))
                assert float((ref - fast).abs().max().item()) < 1e-6
    else:
        tr_h, tr_f, tr_y, _, _ = tr_t
        va_h, va_f, va_y, va_orgs, va_tgt_z = va_t
        te_h, te_f, _, te_orgs, te_tgt_z = te_t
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
        if use_ma:
            s_ep, t_ep, ff_ep, y_ep = tr_s[perm], tr_tr[perm], tr_f[perm].flatten(1), tr_y[perm]
            for start in range(0, n_tr, BATCH):
                end = start + BATCH
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.forward_precomputed(s_ep[start:end], t_ep[start:end], ff_ep[start:end])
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
                    if use_ma:
                        vp = model.forward_precomputed(va_s[start:end], va_tr[start:end], va_f[start:end].flatten(1))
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
    model.load_state_dict({k: v.to("cuda") for k, v in best_state.items()})
    model.eval()

    def _infer_split(split_tup: Any, f_override: Optional[torch.Tensor] = None) -> np.ndarray:
        outs = []
        n_rows = split_tup[0].shape[0]
        f_idx = 2 if use_ma else 1
        with torch.no_grad():
            for start in range(0, n_rows, 2048):
                end = min(start + 2048, n_rows)
                f_in = (f_override if f_override is not None else split_tup[f_idx])[start:end]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_ma:
                        p = model.forward_precomputed(split_tup[0][start:end], split_tup[1][start:end], f_in.flatten(1))
                    else:
                        p = model(split_tup[0][start:end], f_in)
                outs.append(p.float().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    val_pred = _infer_split(va_t)
    test_pred = _infer_split(te_t)

    run_dir = local_out / "runs" / part / src / stn / m_name / f"lr{lr:g}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "epoch": best_epoch, "best_val": best_val}, run_dir / "best.pt")

    val_path = run_dir / "val_predictions.npz"
    test_path = run_dir / "test_predictions.npz"
    np.savez_compressed(val_path, prediction=val_pred, target=va_tgt_z, origins=va_orgs)
    np.savez_compressed(test_path, prediction=test_pred, target=te_tgt_z, origins=te_orgs)

    te_metrics = compute_full_metrics(test_pred, te_tgt_z, st_gpu["raw_power"], te_orgs, st_gpu["meta"], src, stn)

    perturb_res: Dict[str, Any] = {}
    if run_perturb:
        base_mse = te_metrics["mse_z"]
        for p_name in ("gauss_0.1", "gauss_0.2", "gauss_0.3", "shift_-2", "shift_-1", "shift_+1", "shift_+2"):
            pert_f = perturb_future_tensor(te_f, p_name, seed)
            p_arr = _infer_split(te_t, f_override=pert_f)
            err = p_arr.astype(np.float64) - te_tgt_z.astype(np.float64)
            pmse = float(np.mean(err ** 2))
            pmae = float(np.mean(np.abs(err)))
            perturb_res[p_name] = {
                "mse_z": pmse,
                "mae_z": pmae,
                "rel_mse_increase_pct": 100.0 * (pmse - base_mse) / base_mse,
            }

    rec = {
        "part": part,
        "job": {"source": src, "station": stn, "model": m_name, "lr": lr, "seed": seed},
        "params": n_params,
        "best_val_mse": best_val,
        "best_epoch": best_epoch,
        "elapsed_sec": time.perf_counter() - t0,
        "val_pred_relpath": str(val_path.relative_to(local_out)),
        "test_pred_relpath": str(test_path.relative_to(local_out)),
        "perturb": perturb_res,
        "resumed": False,
        **te_metrics,
    }
    atomic_json(ckpt_file, rec)
    return rec


def run_gpu_batch(tasks: List[Dict[str, Any]], workers: int, label: str) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    print(f"\n=== {label}: {len(tasks)} GPU jobs (workers={workers}) ===", flush=True)
    ctx = mp.get_context("spawn")
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futs = [pool.submit(train_eval_supplement_worker, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            jb = r["job"]
            tag = "RESUME" if r.get("resumed") else f"{r['elapsed_sec']:.1f}s"
            if idx <= 8 or idx == len(tasks) or idx % 10 == 0 or not r.get("resumed"):
                print(
                    f"  [{idx:3d}/{len(tasks)}] {jb['source']:7s} {jb['station']:9s} "
                    f"{jb['model']:8s} lr={jb['lr']:g} s={jb['seed']} ep={r['best_epoch']:2d} mse={r['mse_z']:.6f} ({tag})",
                    flush=True,
                )
    return results


# ==============================================================================
# LightGBM (Saving BOTH val & test predictions)
# ==============================================================================
def ensure_lightgbm() -> Any:
    try:
        import lightgbm as lgb  # type: ignore
        return lgb
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm"])
        import lightgbm as lgb  # type: ignore
        return lgb


def build_lgbm_features(history: np.ndarray, future16: np.ndarray, rows: np.ndarray, origins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    orgs = origins[rows]
    in_off = np.arange(-LOOKBACK, 0)
    out_off = np.arange(0, HORIZON)
    h_win = history[orgs[:, None] + in_off, :]
    p_all = h_win[:, :, -1]
    wx = h_win[:, :, :-1]
    x = np.hstack([
        p_all,
        wx[:, -1, :],
        wx.mean(axis=1),
        wx.std(axis=1),
        wx[:, -16:, :].mean(axis=1) - wx[:, -32:-16, :].mean(axis=1),
        future16[rows].reshape(len(rows), -1),
    ]).astype(np.float32)
    y = history[orgs[:, None] + out_off, -1].astype(np.float32)
    return x, y


def run_lightgbm_val_test(
    lgb: Any, src: str, stn: str, npz_path: Path, json_path: Path, local_out: Path, drive_out: Path
) -> Dict[str, Any]:
    ckpt_file = drive_out / "checkpoints" / f"partA_lgb__{src}__{stn}.json"
    if ckpt_file.exists():
        rec = read_json(ckpt_file)
        if (local_out / rec["val_pred_relpath"]).exists() and (local_out / rec["test_pred_relpath"]).exists():
            rec["resumed"] = True
            return rec

    t0 = time.perf_counter()
    st_data = load_prepared_station(npz_path, json_path)
    x_tr, y_tr = build_lgbm_features(st_data["history"], st_data["future_16"], st_data["split_train"], st_data["origins"])
    x_va, y_va = build_lgbm_features(st_data["history"], st_data["future_16"], st_data["split_val"], st_data["origins"])
    x_te, y_te = build_lgbm_features(st_data["history"], st_data["future_16"], st_data["split_test"], st_data["origins"])

    va_preds = np.zeros_like(y_va, dtype=np.float32)
    te_preds = np.zeros_like(y_te, dtype=np.float32)
    n_jobs = max(1, (os.cpu_count() or 8) - 1)
    for h in range(HORIZON):
        d_tr = lgb.Dataset(x_tr, label=y_tr[:, h], free_raw_data=False)
        d_va = lgb.Dataset(x_va, label=y_va[:, h], reference=d_tr, free_raw_data=False)
        params = {
            "objective": "regression",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample_for_bin": 50000,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
            "subsample_freq": 1,
            "seed": 2026 + h,
            "num_threads": n_jobs,
            "verbosity": -1,
            "metric": "l2",
        }
        booster = lgb.train(params, d_tr, num_boost_round=1000, valid_sets=[d_va], callbacks=[lgb.early_stopping(50, verbose=False)])
        va_preds[:, h] = booster.predict(x_va, num_iteration=booster.best_iteration, num_threads=n_jobs).astype(np.float32)
        te_preds[:, h] = booster.predict(x_te, num_iteration=booster.best_iteration, num_threads=n_jobs).astype(np.float32)

    run_dir = local_out / "runs" / "partA_lgb" / src / stn / "lightgbm" / "seed2026"
    run_dir.mkdir(parents=True, exist_ok=True)
    val_path = run_dir / "val_predictions.npz"
    test_path = run_dir / "test_predictions.npz"
    np.savez_compressed(val_path, prediction=va_preds, target=y_va, origins=st_data["origins"][st_data["split_val"]])
    np.savez_compressed(test_path, prediction=te_preds, target=y_te, origins=st_data["origins"][st_data["split_test"]])

    te_metrics = compute_full_metrics(te_preds, y_te, st_data["raw_power"], st_data["origins"][st_data["split_test"]], st_data["meta"], src, stn)
    rec = {
        "part": "partA_lgb",
        "job": {"source": src, "station": stn, "model": "lightgbm", "lr": None, "seed": 2026},
        "elapsed_sec": time.perf_counter() - t0,
        "val_pred_relpath": str(val_path.relative_to(local_out)),
        "test_pred_relpath": str(test_path.relative_to(local_out)),
        "resumed": False,
        **te_metrics,
    }
    atomic_json(ckpt_file, rec)
    return rec


# ==============================================================================
# Task 4b: Split Conformal Prediction & Calendar Block Bootstrap
# ==============================================================================
def split_conformal_horizon_daytime(
    y_val: np.ndarray,
    yhat_val: np.ndarray,
    day_mask_val: np.ndarray,
    y_test: np.ndarray,
    yhat_test: np.ndarray,
    day_mask_test: np.ndarray,
    p_cap: float,
    alphas: Tuple[float, ...] = (0.20, 0.10),
) -> Dict[str, float]:
    y_val = np.asarray(y_val, dtype=np.float64)
    yhat_val = np.maximum(np.asarray(yhat_val, dtype=np.float64), 0.0)
    y_test = np.asarray(y_test, dtype=np.float64)
    yhat_test = np.maximum(np.asarray(yhat_test, dtype=np.float64), 0.0)
    day_mask_val = np.asarray(day_mask_val, dtype=bool)
    day_mask_test = np.asarray(day_mask_test, dtype=bool)

    H = y_val.shape[1]
    out: Dict[str, float] = {}
    for alpha in alphas:
        level = int(round((1.0 - alpha) * 100))
        q_h = np.zeros(H, dtype=np.float64)
        for h in range(H):
            m_val = day_mask_val[:, h]
            scores = np.abs(y_val[m_val, h] - yhat_val[m_val, h])
            n_cal = scores.shape[0]
            k = min(max(int(np.ceil((n_cal + 1) * (1.0 - alpha))), 1), n_cal)
            q_h[h] = float(np.partition(scores, k - 1)[k - 1])

        lower = np.maximum(yhat_test - q_h[None, :], 0.0)
        upper = yhat_test + q_h[None, :]
        yt = y_test[day_mask_test]
        lo = lower[day_mask_test]
        hi = upper[day_mask_test]
        covered = (yt >= lo) & (yt <= hi)
        width = hi - lo
        winkler = width.copy()
        below = yt < lo
        above = yt > hi
        winkler[below] += (2.0 / alpha) * (lo[below] - yt[below])
        winkler[above] += (2.0 / alpha) * (yt[above] - hi[above])
        out[f"PICP_{level}_pct"] = 100.0 * float(np.mean(covered))
        out[f"PINAW_{level}_pct"] = 100.0 * float(np.mean(width)) / p_cap
        out[f"nWinkler_{level}_pct"] = 100.0 * float(np.mean(winkler)) / p_cap
    return out


def calendar_bootstrap_diff(
    st_err_a: Dict[str, Tuple[np.ndarray, np.ndarray]],
    st_err_b: Dict[str, Tuple[np.ndarray, np.ndarray]],
    block_days: int = 3,
    draws: int = 2000,
    seed: int = 20261029,
) -> Dict[str, Any]:
    """Station-averaged moving calendar block bootstrap (B minus A; positive means A has lower error)."""
    all_days = sorted({int(d) for _, (days, _) in st_err_a.items() for d in np.unique(days)})
    day_arr = np.asarray(all_days, dtype=np.int64)
    n_days = len(day_arr)
    day_to_idx = {d: i for i, d in enumerate(all_days)}

    # Pre-bucket squared error sum & window count per station per calendar day index
    per_stn_day_sum: Dict[str, np.ndarray] = {}
    per_stn_day_cnt: Dict[str, np.ndarray] = {}
    for stn in st_err_a:
        da, ea = st_err_a[stn]
        db, eb = st_err_b[stn]
        assert np.array_equal(da, db)
        diff = eb - ea  # positive => A beats B
        d_idx = np.array([day_to_idx[int(x)] for x in da], dtype=np.int64)
        per_stn_day_sum[stn] = np.bincount(d_idx, weights=diff, minlength=n_days)
        per_stn_day_cnt[stn] = np.bincount(d_idx, minlength=n_days).astype(np.float64)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / float(block_days)))
    valid_starts = n_days - block_days + 1
    diffs = []
    rejected = 0
    while len(diffs) < draws:
        starts = rng.integers(0, valid_starts, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_days) for s in starts])[:n_days]
        mult = np.bincount(idx, minlength=n_days).astype(np.float64)
        ok = True
        stn_means = []
        for stn in per_stn_day_sum:
            c = float(np.dot(mult, per_stn_day_cnt[stn]))
            if c <= 0:
                ok = False
                break
            stn_means.append(float(np.dot(mult, per_stn_day_sum[stn])) / c)
        if not ok:
            rejected += 1
            continue
        diffs.append(float(st.mean(stn_means)))

    diffs_arr = np.sort(np.asarray(diffs, dtype=np.float64))
    lo, hi = float(np.percentile(diffs_arr, 2.5)), float(np.percentile(diffs_arr, 97.5))
    pt = float(st.mean(float(np.sum(per_stn_day_sum[s]) / np.sum(per_stn_day_cnt[s])) for s in per_stn_day_sum))
    return {"point_diff_b_minus_a": pt, "ci95": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0), "rejected": rejected}


# ==============================================================================
# Stage Helpers & Main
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-zip", type=Path, default=Path("/content/drive/MyDrive/TSF_colab/povd_h16_lr4h_bundle.zip"))
    parser.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/TSF_colab/out_supplement"))
    parser.add_argument("--local-root", type=Path, default=Path("/content/prepared_supplement_local"))
    parser.add_argument("--local-out", type=Path, default=Path("/content/out_supplement_local"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--parts", type=str, default="all", help="A, B, or all")
    args = parser.parse_args()

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need CUDA BF16 GPU (L4)"
    install_runtime_shims()
    workers = resolve_default_workers(args.workers)
    wanted = {"A", "B"} if args.parts.lower() == "all" else {x.strip().upper() for x in args.parts.split(",") if x.strip()}

    t_all = time.perf_counter()
    main_root = ensure_local_zip(args.bundle_zip, Path("/content/bundle_supplement_local.zip"), args.local_root, "PVOD/station00.json")
    main_prep = next(main_root.rglob("PVOD/station00.json")).parent.parent
    upstream_dir = next(main_root.rglob("upstream/tide.py")).parent
    args.local_out.mkdir(parents=True, exist_ok=True)
    args.drive_out.mkdir(parents=True, exist_ok=True)

    summary_out: Dict[str, Any] = {"parts": sorted(wanted)}
    all_neural_records: List[Dict[str, Any]] = []
    lgbm_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Part A: Re-run Main DPF-Net + TiDE + LightGBM (Val+Test) -> Conformal + Perturb
    # ------------------------------------------------------------------
    if "A" in wanted:
        pa_tasks = [
            {
                "part": "partA_main",
                "npz_path": str(main_prep / src / f"{stn}.npz"),
                "json_path": str(main_prep / src / f"{stn}.json"),
                "source": src,
                "station": stn,
                "model": m,
                "lr": MAIN_LR[src][m],
                "seed": seed,
                "hist_cols": None,
                "run_perturb": True,
                "local_out": str(args.local_out),
                "drive_out": str(args.drive_out),
                "upstream_dir": str(upstream_dir),
            }
            for src in ("PVOD", "SolarDB")
            for stn in MAIN_STATIONS[src]
            for m in ("dpf_net", "tide")
            for seed in SEEDS
        ]
        pa_recs = run_gpu_batch(pa_tasks, workers, "Part A: Main DPF-Net & TiDE (78 jobs, val+test+perturb)")
        all_neural_records.extend(pa_recs)

        lgb = ensure_lightgbm()
        print("\n=== Part A: LightGBM 13 stations (val+test predictions) ===", flush=True)
        for src in ("PVOD", "SolarDB"):
            for stn in MAIN_STATIONS[src]:
                r = run_lightgbm_val_test(
                    lgb, src, stn, main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json", args.local_out, args.drive_out
                )
                lgbm_records.append(r)
                print(f"  LGB {src:7s} {stn:9s} | MSE={r['mse_z']:.6f} MAE={r['mae_z']:.6f}", flush=True)

        # Task 4b: Horizon-wise Daytime Split Conformal Prediction
        print("\n=== Computing Task 4b: Horizon-wise Daytime Split Conformal (float64) ===", flush=True)
        conformal_res: Dict[str, Any] = {}
        st_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for src in ("PVOD", "SolarDB"):
            cap_stns = PVOD_CAP_OK if src == "PVOD" else MAIN_STATIONS["SolarDB"]
            conformal_res[src] = {"stations_included": cap_stns, "models": {}}
            for stn in cap_stns:
                sd = load_prepared_station(main_prep / src / f"{stn}.npz", main_prep / src / f"{stn}.json")
                steps = np.arange(HORIZON)
                va_orgs = sd["origins"][sd["split_val"]]
                te_orgs = sd["origins"][sd["split_test"]]
                st_cache[(src, stn)] = {
                    "sd": sd,
                    "cap": station_capacity(src, stn, sd["meta"]),
                    "mean_p": float(sd["meta"]["power_audit"]["training_mean"]),
                    "std_p": float(sd["meta"]["power_audit"]["training_std"]),
                    "y_val_raw": sd["raw_power"][va_orgs[:, None] + steps],
                    "y_te_raw": sd["raw_power"][te_orgs[:, None] + steps],
                    "m_val": step_day_mask_for(src, sd, sd["split_val"]),
                    "m_te": step_day_mask_for(src, sd, sd["split_test"]),
                }

            for m_key, s_list in (("dpf_net", SEEDS), ("tide", SEEDS), ("lightgbm", (2026,))):
                per_stn: Dict[str, Any] = {}
                for stn in cap_stns:
                    sc = st_cache[(src, stn)]
                    seed_metrics = []
                    for seed in s_list:
                        if m_key == "lightgbm":
                            rec = next(r for r in lgbm_records if r["job"]["source"] == src and r["job"]["station"] == stn)
                        else:
                            rec = next(
                                r for r in pa_recs
                                if r["job"]["source"] == src and r["job"]["station"] == stn
                                and r["job"]["model"] == m_key and r["job"]["seed"] == seed
                            )
                        vp = np.load(args.local_out / rec["val_pred_relpath"])["prediction"].astype(np.float64) * sc["std_p"] + sc["mean_p"]
                        tp = np.load(args.local_out / rec["test_pred_relpath"])["prediction"].astype(np.float64) * sc["std_p"] + sc["mean_p"]
                        seed_metrics.append(
                            split_conformal_horizon_daytime(
                                sc["y_val_raw"], vp, sc["m_val"], sc["y_te_raw"], tp, sc["m_te"], sc["cap"]
                            )
                        )
                    per_stn[stn] = {k: float(st.mean(d[k] for d in seed_metrics)) for k in seed_metrics[0]}
                    per_stn[stn]["per_seed"] = {str(s): d for s, d in zip(s_list, seed_metrics)}

                m_keys = [k for k in next(iter(per_stn.values())) if k != "per_seed"]
                macro = {k: float(st.mean(per_stn[stn][k] for stn in cap_stns)) for k in m_keys}
                if len(s_list) > 1:
                    s_macros = [
                        {k: float(st.mean(per_stn[stn]["per_seed"][str(s)][k] for stn in cap_stns)) for k in m_keys}
                        for s in s_list
                    ]
                    macro_sd = {k: float(st.stdev([sm[k] for sm in s_macros])) for k in m_keys}
                else:
                    macro_sd = {k: 0.0 for k in m_keys}
                conformal_res[src]["models"][m_key] = {"macro_mean": macro, "macro_seed_sd": macro_sd, "per_station": per_stn}
        summary_out["task4b_conformal"] = conformal_res

        # Task 7b: Aggregate Future-NWP Perturbation Results
        perturb_summary: Dict[str, Any] = {}
        pert_keys = ("gauss_0.1", "gauss_0.2", "gauss_0.3", "shift_-2", "shift_-1", "shift_+1", "shift_+2")
        for src in ("PVOD", "SolarDB"):
            perturb_summary[src] = {}
            for m_key in ("dpf_net", "tide"):
                sub = [r for r in pa_recs if r["job"]["source"] == src and r["job"]["model"] == m_key]
                base_macro = float(st.mean(r["mse_z"] for r in sub))
                p_out: Dict[str, Any] = {"clean_mse_z": base_macro}
                for pk in pert_keys:
                    pm = float(st.mean(r["perturb"][pk]["mse_z"] for r in sub))
                    p_out[pk] = {"mse_z": pm, "macro_rel_increase_pct": 100.0 * (pm - base_macro) / base_macro}
                perturb_summary[src][m_key] = p_out
        summary_out["task7b_nwp_perturbations"] = perturb_summary

    # ------------------------------------------------------------------
    # Part B (Task 7a): PVOD No-LMD (Pure NWP, C=8, F=7)
    # ------------------------------------------------------------------
    if "B" in wanted:
        # Stage 1: Dev LR selection on PVOD/station00 seed 2026
        s1_tasks = [
            {
                "part": "partB_pvod_nolmd",
                "npz_path": str(main_prep / "PVOD/station00.npz"),
                "json_path": str(main_prep / "PVOD/station00.json"),
                "source": "PVOD",
                "station": "station00",
                "model": m,
                "lr": lr,
                "seed": 2026,
                "hist_cols": PVOD_NOLMD_COLS,
                "run_perturb": False,
                "local_out": str(args.local_out),
                "drive_out": str(args.drive_out),
                "upstream_dir": str(upstream_dir),
            }
            for m in ("dpf_net", "tide")
            for lr in LRS
        ]
        s1_recs = run_gpu_batch(s1_tasks, min(workers, len(s1_tasks)), "Part B Stage 1 Dev LR Search (PVOD No-LMD)")
        s1_map = {(r["job"]["model"], r["job"]["lr"]): r for r in s1_recs}
        lr_sel_b: Dict[str, Any] = {}
        pb_recs: List[Dict[str, Any]] = []
        s2_tasks: List[Dict[str, Any]] = []
        for m in ("dpf_net", "tide"):
            v3 = s1_map[(m, 0.0003)]["best_val_mse"]
            v7 = s1_map[(m, 0.0007)]["best_val_mse"]
            sel = 0.0003 if v3 <= v7 else 0.0007
            lr_sel_b[m] = {"selected_lr": sel, "val_mse_0003": v3, "val_mse_0007": v7}
            print(f"  No-LMD LR_SEL {m:8s} -> {sel:g} (0.0003={v3:.6f}, 0.0007={v7:.6f})", flush=True)
            for stn in MAIN_STATIONS["PVOD"]:
                for seed in SEEDS:
                    if stn == "station00" and seed == 2026:
                        pb_recs.append(s1_map[(m, sel)])
                    else:
                        s2_tasks.append(
                            {
                                "part": "partB_pvod_nolmd",
                                "npz_path": str(main_prep / "PVOD" / f"{stn}.npz"),
                                "json_path": str(main_prep / "PVOD" / f"{stn}.json"),
                                "source": "PVOD",
                                "station": stn,
                                "model": m,
                                "lr": sel,
                                "seed": seed,
                                "hist_cols": PVOD_NOLMD_COLS,
                                "run_perturb": False,
                                "local_out": str(args.local_out),
                                "drive_out": str(args.drive_out),
                                "upstream_dir": str(upstream_dir),
                            }
                        )
        pb_recs.extend(run_gpu_batch(s2_tasks, workers, "Part B Stage 2 PVOD No-LMD (58 jobs)"))
        all_neural_records.extend(pb_recs)

        # Summarize No-LMD + 3-day calendar bootstrap (TiDE minus DPF-Net)
        nolmd_summary: Dict[str, Any] = {"lr_selection": lr_sel_b, "models": {}}
        st_err_by_model: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"dpf_net": {}, "tide": {}}
        for m in ("dpf_net", "tide"):
            sub = [r for r in pb_recs if r["job"]["model"] == m]
            by_seed_mse = [st.mean(r["mse_z"] for r in sub if r["job"]["seed"] == s) for s in SEEDS]
            by_seed_mae = [st.mean(r["mae_z"] for r in sub if r["job"]["seed"] == s) for s in SEEDS]
            sub_cap = [r for r in sub if r["job"]["station"] in PVOD_CAP_OK]
            per_stn_mse = {stn: float(st.mean(r["mse_z"] for r in sub if r["job"]["station"] == stn)) for stn in MAIN_STATIONS["PVOD"]}
            nolmd_summary["models"][m] = {
                "params": sub[0]["params"],
                "lr": sub[0]["job"]["lr"],
                "mse_z": float(st.mean(by_seed_mse)),
                "mse_seed_sd": float(st.stdev(by_seed_mse)),
                "mae_z": float(st.mean(by_seed_mae)),
                "mae_seed_sd": float(st.stdev(by_seed_mae)),
                "clip0_mse_z": float(st.mean(r["clip0_mse_z"] for r in sub)),
                "clip0_mae_z": float(st.mean(r["clip0_mae_z"] for r in sub)),
                "nrmse_9stn_pct": float(st.mean(r["nrmse_pct"] for r in sub_cap)),
                "nmae_9stn_pct": float(st.mean(r["nmae_pct"] for r in sub_cap)),
                "r2": float(st.mean(r["r2"] for r in sub)),
                "skill24_pct": float(st.mean(r["skill24_pct"] for r in sub)),
                "per_station_mse_z": per_stn_mse,
            }
            for stn in MAIN_STATIONS["PVOD"]:
                sd = load_prepared_station(main_prep / "PVOD" / f"{stn}.npz", main_prep / "PVOD" / f"{stn}.json")
                seed_sq = []
                for s in SEEDS:
                    rec = next(r for r in sub if r["job"]["station"] == stn and r["job"]["seed"] == s)
                    zp = np.load(args.local_out / rec["test_pred_relpath"])
                    err = zp["prediction"].astype(np.float64) - zp["target"].astype(np.float64)
                    seed_sq.append(np.mean(err ** 2, axis=1))
                orgs = sd["origins"][sd["split_test"]]
                days = (sd["times"][orgs] // 1440).astype(np.int64)
                st_err_by_model[m][stn] = (days, np.mean(seed_sq, axis=0))

        nolmd_summary["bootstrap_3d_tide_minus_dpf"] = calendar_bootstrap_diff(
            st_err_by_model["dpf_net"], st_err_by_model["tide"], block_days=3
        )
        nolmd_summary["dpf_wins_vs_tide_stations"] = sum(
            1 for stn in MAIN_STATIONS["PVOD"]
            if nolmd_summary["models"]["dpf_net"]["per_station_mse_z"][stn] < nolmd_summary["models"]["tide"]["per_station_mse_z"][stn]
        )
        summary_out["task7a_pvod_nolmd"] = nolmd_summary

    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "numpy_version": np.__version__,
        "workers": workers,
        "total_wall_seconds": time.perf_counter() - t_all,
    }
    summary_out["env"] = env_info

    # Build readable REPORT.md
    rlines = [
        "# DPF-Net Supplement Experiments Report (Colab NVIDIA L4)",
        "",
        f"- Wall time: **{env_info['total_wall_seconds']:.1f}s** (`workers={workers}`)",
        f"- GPU: `{env_info['gpu_name']}` | PyTorch `{env_info['torch_version']}`",
    ]
    if "task4b_conformal" in summary_out:
        rlines.extend(["", "## Task 4b: Horizon-wise Daytime Split Conformal (PICP / PINAW / nWinkler %)", "",
                        "| Dataset | Model | 80% PICP | 80% PINAW | 80% nWinkler | 90% PICP | 90% PINAW | 90% nWinkler |",
                        "|---|---|---:|---:|---:|---:|---:|---:|"])
        for src in ("PVOD", "SolarDB"):
            for mk in ("dpf_net", "tide", "lightgbm"):
                mm = summary_out["task4b_conformal"][src]["models"][mk]["macro_mean"]
                rlines.append(
                    f"| {src} | {mk} | {mm['PICP_80_pct']:.2f} | {mm['PINAW_80_pct']:.2f} | {mm['nWinkler_80_pct']:.2f} | "
                    f"{mm['PICP_90_pct']:.2f} | {mm['PINAW_90_pct']:.2f} | {mm['nWinkler_90_pct']:.2f} |"
                )
    if "task7b_nwp_perturbations" in summary_out:
        rlines.extend(["", "## Task 7b: Future NWP Perturbations (MSE_z & Relative % Increase)", "",
                        "| Dataset | Model | Clean | gauss_0.1 | gauss_0.2 | gauss_0.3 | shift_-1 | shift_+1 | shift_-2 | shift_+2 |",
                        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for src in ("PVOD", "SolarDB"):
            for mk in ("dpf_net", "tide"):
                p = summary_out["task7b_nwp_perturbations"][src][mk]
                cells = [f"{p[k]['mse_z']:.4f} (+{p[k]['macro_rel_increase_pct']:.1f}%)" for k in ("gauss_0.1", "gauss_0.2", "gauss_0.3", "shift_-1", "shift_+1", "shift_-2", "shift_+2")]
                rlines.append(f"| {src} | {mk} | {p['clean_mse_z']:.4f} | " + " | ".join(cells) + " |")
    if "task7a_pvod_nolmd" in summary_out:
        nl = summary_out["task7a_pvod_nolmd"]
        rlines.extend(["", "## Task 7a: PVOD No-LMD (Pure NWP, C=8, F=7)", "",
                        "| Model | Params | LR | MSE_z ± SD | MAE_z ± SD | nRMSE(9stn%) | nMAE(9stn%) | R2 | Skill24h |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for mk in ("dpf_net", "tide"):
            d = nl["models"][mk]
            rlines.append(
                f"| {mk} | {d['params']:,} | {d['lr']:g} | {d['mse_z']:.6f} ± {d['mse_seed_sd']:.6f} | "
                f"{d['mae_z']:.6f} ± {d['mae_seed_sd']:.6f} | {d['nrmse_9stn_pct']:.2f}% | {d['nmae_9stn_pct']:.2f}% | "
                f"{d['r2']:.4f} | +{d['skill24_pct']:.2f}% |"
            )
        ci = nl["bootstrap_3d_tide_minus_dpf"]
        rlines.append(f"\n- DPF-Net vs TiDE 3-day CI (TiDE - DPF): `[{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}]` | DPF station wins: `{nl['dpf_wins_vs_tide_stations']}/10`")

    report_md = "\n".join(rlines) + "\n"
    atomic_json(args.local_out / "supplement_summary.json", summary_out)
    atomic_json(args.local_out / "neural_records.json", {"records": all_neural_records})
    atomic_json(args.local_out / "lgbm_records.json", {"records": lgbm_records})
    (args.local_out / "REPORT.md").write_text(report_md, encoding="utf-8")

    local_zip = args.local_out.parent / "outputs_supplement_light.zip"
    zip_cnt = 0
    with zipfile.ZipFile(local_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(args.local_out.rglob("*")):
            if p.is_file() and (p.suffix in (".json", ".npz") or p.name == "REPORT.md"):
                zf.write(p, p.relative_to(args.local_out))
                zip_cnt += 1

    for fn in ("supplement_summary.json", "neural_records.json", "lgbm_records.json", "REPORT.md"):
        shutil.copy2(args.local_out / fn, args.drive_out / fn)
    drive_zip = args.drive_out / "outputs_supplement_light.zip"
    shutil.copy2(local_zip, drive_zip)

    print("\n" + report_md, flush=True)
    print(f"Archived {zip_cnt} files -> {drive_zip} ({drive_zip.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    print(f"DONE ALL IN {env_info['total_wall_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
