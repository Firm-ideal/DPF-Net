# -*- coding: utf-8 -*-
"""Standalone float64 evaluation helpers for horizon-wise daytime Split Conformal
prediction intervals, 15m/1h ramp event detection, and daytime tail errors.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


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
    """Horizon-wise (h=1..H) daytime Split Conformal Prediction in float64."""
    y_val = np.asarray(y_val, dtype=np.float64)
    yhat_val = np.maximum(np.asarray(yhat_val, dtype=np.float64), 0.0)
    y_test = np.asarray(y_test, dtype=np.float64)
    yhat_test = np.maximum(np.asarray(yhat_test, dtype=np.float64), 0.0)
    day_mask_val = np.asarray(day_mask_val, dtype=bool)
    day_mask_test = np.asarray(day_mask_test, dtype=bool)

    horizon = y_val.shape[1]
    out: Dict[str, float] = {}
    for alpha in alphas:
        level = int(round((1.0 - alpha) * 100))
        q_h = np.zeros(horizon, dtype=np.float64)
        for h in range(horizon):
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


def eval_ramp_events_and_tails(
    y_test: np.ndarray,
    yhat_test: np.ndarray,
    day_mask_test: np.ndarray,
    p_cap: float,
    step_ramp_ratio: float = 0.10,
    hour_ramp_ratio: float = 0.15,
) -> Dict[str, Any]:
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
