# -*- coding: utf-8 -*-
"""EPSR Task 4a (Zero-Retraining, Pure Local NumPy):
Compute 15-min (10% P_cap) and 1-hour (15% P_cap) ramp event detection metrics
(POD, FAR, CSI, F1) and pure-daytime tail errors (Day_nAE_P95%, Day_nAE_P99%)
in float64 across DPF-Net, TiDE(h=16), Cross-Unet, and LightGBM on PVOD (9 cap-ok
stations, excl. station04) and SolarDB (3 stations: pp1, pp3, pp6).
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import statistics as st
import sys
from typing import Any, Dict, List, Tuple
import zipfile

import numpy as np

CLEAN_DIR = Path(__file__).resolve().parent
ROOT = CLEAN_DIR.parent
RESULTS = CLEAN_DIR / "results"
LR4H_ZIP = ROOT / "work/colab_h16_lr4h_20261124/outputs_lr4h_light.zip"
P12_ZIP = ROOT / "work/colab_h16_lr4h_20261124/outputs_dpf_p1_p2_light.zip"
AGROUP_RUNS = ROOT / "outputs/a_group_benchmark_20261101/runs"

sys.path.insert(0, str(CLEAN_DIR))
from run_r2_micro_audits_numpy import (  # noqa: E402
    MAIN_STATIONS,
    SEEDS,
    SOURCES,
    load_pvod_caps,
    load_station_static,
    step_day_mask_for,
)


def eval_ramp_events_and_tails(
    y_test: np.ndarray,
    yhat_test: np.ndarray,
    day_mask_test: np.ndarray,
    p_cap: float,
    step_ramp_ratio: float = 0.10,
    hour_ramp_ratio: float = 0.15,
) -> Dict[str, float]:
    """Compute 15m/1h ramp event POD/FAR/CSI/F1 and daytime P95/P99 nAE(%)."""
    y_test = np.asarray(y_test, dtype=np.float64)
    yhat_test = np.maximum(np.asarray(yhat_test, dtype=np.float64), 0.0)
    day_mask_test = np.asarray(day_mask_test, dtype=bool)

    def _binary_metrics(obs_event: np.ndarray, pred_event: np.ndarray, prefix: str) -> Dict[str, Any]:
        tp = int(np.sum(obs_event & pred_event))
        fp = int(np.sum((~obs_event) & pred_event))
        fn = int(np.sum(obs_event & (~pred_event)))
        pod = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else None
        far = (100.0 * fp / (tp + fp)) if (tp + fp) > 0 else None
        csi = (100.0 * tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else None
        f1 = (100.0 * (2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        return {
            f"{prefix}_tp": tp,
            f"{prefix}_fp": fp,
            f"{prefix}_fn": fn,
            f"{prefix}_events": tp + fn,
            f"{prefix}_pred_events": tp + fp,
            f"{prefix}_POD_pct": pod,
            f"{prefix}_FAR_pct": far,
            f"{prefix}_CSI_pct": csi,
            f"{prefix}_F1_pct": f1,
        }

    obs_max_step = np.max(np.abs(np.diff(y_test, axis=1)), axis=1)
    pred_max_step = np.max(np.abs(np.diff(yhat_test, axis=1)), axis=1)
    res_step = _binary_metrics(
        obs_max_step >= step_ramp_ratio * p_cap,
        pred_max_step >= step_ramp_ratio * p_cap,
        prefix="Ramp15m_10pct",
    )

    obs_max_1h = np.max(np.abs(y_test[:, 4:] - y_test[:, :-4]), axis=1)
    pred_max_1h = np.max(np.abs(yhat_test[:, 4:] - yhat_test[:, :-4]), axis=1)
    res_1h = _binary_metrics(
        obs_max_1h >= hour_ramp_ratio * p_cap,
        pred_max_1h >= hour_ramp_ratio * p_cap,
        prefix="Ramp1h_15pct",
    )

    abs_err_day = 100.0 * np.abs(yhat_test[day_mask_test] - y_test[day_mask_test]) / p_cap
    res_tail = {
        "Day_nAE_P95_pct": float(np.percentile(abs_err_day, 95)),
        "Day_nAE_P99_pct": float(np.percentile(abs_err_day, 99)),
        "Day_nMAE_pct": float(np.mean(abs_err_day)),
    }
    return {**res_step, **res_1h, **res_tail}


def load_pred_z(
    model_key: str,
    src: str,
    stn: str,
    seed: int,
    zf_lr4h: zipfile.ZipFile,
    zf_p12: zipfile.ZipFile,
) -> np.ndarray:
    if model_key == "dpf_net":
        p = CLEAN_DIR / "predictions/dpf_net" / src / stn / f"seed{seed}.npz"
        with np.load(p, allow_pickle=False) as z:
            return z["prediction"].astype(np.float64)
    if model_key == "tide_h16":
        lr = "0.0007" if src == "PVOD" else "0.0003"
        rel = f"runs/{src}/{stn}/tide/h16_lr{lr}_seed{seed}/test_predictions.npz"
        with zf_lr4h.open(rel) as fp:
            with np.load(io.BytesIO(fp.read()), allow_pickle=False) as z:
                return z["prediction"].astype(np.float64)
    if model_key == "cross_unet":
        p = AGROUP_RUNS / src / stn / "cross_unet" / f"h16_lr0.0003_seed{seed}" / "test_predictions.npz"
        with np.load(p, allow_pickle=False) as z:
            return z["prediction"].astype(np.float64)
    if model_key == "lightgbm":
        rel = f"runs/part1_lgb/main/{src}/{stn}/lightgbm/seed2026/test_predictions.npz"
        with zf_p12.open(rel) as fp:
            with np.load(io.BytesIO(fp.read()), allow_pickle=False) as z:
                return z["prediction"].astype(np.float64)
    raise ValueError(model_key)


def main() -> int:
    pvod_caps = load_pvod_caps()
    static_cache = {(src, stn): load_station_static(src, stn, pvod_caps) for src in SOURCES for stn in MAIN_STATIONS[src]}
    steps_out = np.arange(16)

    models = ("dpf_net", "tide_h16", "cross_unet", "lightgbm")
    out: Dict[str, Any] = {
        "protocol": {
            "scope": "Zero-retraining ramp event detection and daytime tail error evaluation in float64",
            "postproc": "clip0 (max(0, y_hat)) applied uniformly before ramp & tail calculations",
            "cap_filter": "PVOD 9 cap-ok stations (excluding station04: max/cap=1.338x > 1.05x); SolarDB 3 stations",
            "step_day_mask": "PVOD: G_nwp > 5 W/m^2; SolarDB: NOAA alpha_sun > 0 deg",
            "thresholds": {"step_ramp_15m": "10% P_cap", "hour_ramp_1h": "15% P_cap"},
        },
        "by_source": {},
    }

    with zipfile.ZipFile(LR4H_ZIP, "r") as zf_lr4h, zipfile.ZipFile(P12_ZIP, "r") as zf_p12:
        for src in SOURCES:
            cap_stns = [stn for stn in MAIN_STATIONS[src] if static_cache[(src, stn)]["cap_ok"]]
            src_res: Dict[str, Any] = {"stations_included": cap_stns, "models": {}}

            for m in models:
                seed_list = [2026] if m == "lightgbm" else list(SEEDS)
                per_stn: Dict[str, Any] = {}
                for stn in cap_stns:
                    sd = static_cache[(src, stn)]
                    te_orgs = sd["origins"][sd["te"]]
                    mean_p = float(sd["meta"]["power_audit"]["training_mean"])
                    std_p = float(sd["meta"]["power_audit"]["training_std"])
                    tgt_raw = sd["raw"][te_orgs[:, None] + steps_out]
                    mask = step_day_mask_for(src, sd, sd["te"], te_orgs, sd["future16"][sd["te"]])

                    s_metrics: List[Dict[str, float]] = []
                    for seed in seed_list:
                        pred_z = load_pred_z(m, src, stn, seed, zf_lr4h, zf_p12)
                        assert pred_z.shape == tgt_raw.shape, (m, src, stn, pred_z.shape, tgt_raw.shape)
                        pred_raw = pred_z * std_p + mean_p
                        s_metrics.append(eval_ramp_events_and_tails(tgt_raw, pred_raw, mask, sd["cap"]))

                    def _mean_or_none(vals: List[Any]) -> Any:
                        clean = [float(v) for v in vals if v is not None]
                        return float(st.mean(clean)) if clean else None

                    per_stn[stn] = {
                        k: _mean_or_none([d[k] for d in s_metrics])
                        for k in s_metrics[0].keys()
                    }
                    per_stn[stn]["per_seed"] = {str(s): d for s, d in zip(seed_list, s_metrics)}

                metric_keys = [k for k in next(iter(per_stn.values())).keys() if k != "per_seed"]

                def _macro_mean_or_none(vals: List[Any]) -> Any:
                    clean = [float(v) for v in vals if v is not None]
                    return float(st.mean(clean)) if clean else None

                macro = {k: _macro_mean_or_none([per_stn[stn][k] for stn in cap_stns]) for k in metric_keys}

                pooled: Dict[str, Any] = {}
                for pfx in ("Ramp15m_10pct", "Ramp1h_15pct"):
                    tp_s = sum(int(per_stn[stn]["per_seed"][str(s)][f"{pfx}_tp"]) for stn in cap_stns for s in seed_list)
                    fp_s = sum(int(per_stn[stn]["per_seed"][str(s)][f"{pfx}_fp"]) for stn in cap_stns for s in seed_list)
                    fn_s = sum(int(per_stn[stn]["per_seed"][str(s)][f"{pfx}_fn"]) for stn in cap_stns for s in seed_list)
                    pooled[f"{pfx}_POD_pct"] = (100.0 * tp_s / (tp_s + fn_s)) if (tp_s + fn_s) > 0 else None
                    pooled[f"{pfx}_FAR_pct"] = (100.0 * fp_s / (tp_s + fp_s)) if (tp_s + fp_s) > 0 else None
                    pooled[f"{pfx}_CSI_pct"] = (100.0 * tp_s / (tp_s + fp_s + fn_s)) if (tp_s + fp_s + fn_s) > 0 else None
                    pooled[f"{pfx}_F1_pct"] = (100.0 * (2 * tp_s) / (2 * tp_s + fp_s + fn_s)) if (2 * tp_s + fp_s + fn_s) > 0 else None

                if len(seed_list) > 1:
                    seed_macros = []
                    for i in range(len(seed_list)):
                        seed_macros.append({
                            k: _macro_mean_or_none([per_stn[stn]["per_seed"][str(seed_list[i])][k] for stn in cap_stns])
                            for k in metric_keys
                        })
                    macro_sd = {
                        k: (float(st.stdev([sm[k] for sm in seed_macros])) if all(sm[k] is not None for sm in seed_macros) else None)
                        for k in metric_keys
                    }
                else:
                    macro_sd = {k: 0.0 for k in metric_keys}

                src_res["models"][m] = {
                    "macro_mean": macro,
                    "macro_seed_sd": macro_sd,
                    "pooled_micro": pooled,
                    "per_station": per_stn,
                }
            out["by_source"][src] = src_res

    out_path = RESULTS / "epsr_ramps_and_tails.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def _fmt(v: Any) -> str:
        return "—" if v is None else f"{v:.2f}"

    print("\n=== EPSR Task 4a: Ramp Events & Daytime Tail Errors (float64, clip0) ===")
    print("| Dataset | Model | 15m POD/FAR/F1(%) | 1h POD/FAR/F1(%) | Day nMAE(%) | Day P95(%) | Day P99(%) |")
    print("|---|---|---|---|---:|---:|---:|")
    for src in SOURCES:
        for m in models:
            mm = out["by_source"][src]["models"][m]["macro_mean"]
            pm = out["by_source"][src]["models"][m]["pooled_micro"]
            print(
                f"| {src} | {m} | "
                f"{_fmt(mm['Ramp15m_10pct_POD_pct'])} / {_fmt(pm['Ramp15m_10pct_FAR_pct'])} / {_fmt(mm['Ramp15m_10pct_F1_pct'])} | "
                f"{_fmt(mm['Ramp1h_15pct_POD_pct'])} / {_fmt(pm['Ramp1h_15pct_FAR_pct'])} / {_fmt(mm['Ramp1h_15pct_F1_pct'])} | "
                f"{mm['Day_nMAE_pct']:.2f} | {mm['Day_nAE_P95_pct']:.2f} | {mm['Day_nAE_P99_pct']:.2f} |"
            )
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
