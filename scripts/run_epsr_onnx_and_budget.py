# -*- coding: utf-8 -*-
"""EPSR Task 5 (Zero-GPU, Local CPU):
Measure single-thread ONNX Runtime latency, file footprint, and isolated child-process
RSS memory vs LightGBM (16 boosters) on PVOD/station00 and SolarDB/pp1, then compute
the 10,000-station 15-min (900s) regional dispatch engineering budget.
Runs under D:\\Python\\python.exe (Python 3.9 + onnxruntime + lightgbm + psutil).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics as st
import subprocess
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

CLEAN_DIR = Path(__file__).resolve().parent
ROOT = CLEAN_DIR.parent
FROZEN_PREP = ROOT / "outputs/a_group_benchmark_20261101/prepared"
RESULTS = CLEAN_DIR / "results"
ONNX_DIR = RESULTS / "onnx"
LOOKBACK = 96
HORIZON = 16


def time_fn(fn: Any, warmup: int = 20, reps: int = 200, rounds: int = 3) -> Dict[str, float]:
    med_b, p95_b = [], []
    for _ in range(rounds):
        for _ in range(warmup):
            _ = fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        med_b.append(st.median(ts))
        p95_b.append(ts[int(0.95 * len(ts))])
    return {"med_ms": float(st.median(med_b)), "p95_ms": float(st.median(p95_b))}


def worker_onnx(src: str) -> Dict[str, Any]:
    import onnxruntime as ort  # type: ignore
    import psutil  # type: ignore

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 ** 2)

    onnx_path = ONNX_DIR / f"dpf_folded1_{src.lower()}.onnx"
    ref_npz = np.load(ONNX_DIR / f"dpf_folded1_{src.lower()}_ref.npz", allow_pickle=False)
    hx64 = ref_npz["hx_b64"]
    fx64 = ref_npz["fx_b64"]
    ref_b1 = ref_npz["ref_b1"]
    ref_b64 = ref_npz["ref_b64"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    rss_after_load_mb = proc.memory_info().rss / (1024.0 ** 2)

    out_b1 = sess.run(None, {"hist_x": hx64[:1], "fut_w": fx64[:1]})[0]
    out_b64 = sess.run(None, {"hist_x": hx64, "fut_w": fx64})[0]
    max_diff_b1 = float(np.max(np.abs(out_b1 - ref_b1)))
    max_diff_b64 = float(np.max(np.abs(out_b64 - ref_b64)))
    assert max_diff_b1 < 1e-4 and max_diff_b64 < 1e-4, (src, max_diff_b1, max_diff_b64)

    t_b1 = time_fn(lambda: sess.run(None, {"hist_x": hx64[:1], "fut_w": fx64[:1]}))
    t_b64 = time_fn(lambda: sess.run(None, {"hist_x": hx64, "fut_w": fx64}))
    rss_peak_mb = proc.memory_info().rss / (1024.0 ** 2)

    return {
        "engine": f"onnxruntime {ort.__version__}",
        "source": src,
        "onnx_file_kb": onnx_path.stat().st_size / 1024.0,
        "max_abs_diff_vs_pytorch_b1": max_diff_b1,
        "max_abs_diff_vs_pytorch_b64": max_diff_b64,
        "rss_before_load_mb": rss_before_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "rss_load_delta_mb": rss_after_load_mb - rss_before_mb,
        "rss_after_infer_mb": rss_peak_mb,
        "B1": t_b1,
        "B64": t_b64,
    }


def prepare_lgbm_saved_boosters(src: str, stn: str) -> Path:
    import lightgbm as lgb  # type: ignore
    sys.path.insert(0, str(CLEAN_DIR))
    from run_lgbm_cpu_benchmark import build_lgbm_features  # noqa: E402

    out_dir = ONNX_DIR / f"lgbm_{src.lower()}_{stn}"
    if out_dir.exists() and len(list(out_dir.glob("booster_h*.txt"))) == HORIZON:
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(FROZEN_PREP / src / f"{stn}.npz")
    history = z["history"].astype(np.float32)
    future_16 = z["future_16"].astype(np.float32)
    origins = z["origins"].astype(np.int64)
    split_tr = z["split_train"].astype(np.int64)
    split_va = z["split_val"].astype(np.int64)

    x_tr, y_tr = build_lgbm_features(history, future_16, split_tr, origins)
    x_va, y_va = build_lgbm_features(history, future_16, split_va, origins)
    n_train_threads = max(1, (os.cpu_count() or 8) - 1)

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
            "num_threads": n_train_threads,
            "verbosity": -1,
            "metric": "l2",
        }
        booster = lgb.train(
            params,
            d_tr,
            num_boost_round=1000,
            valid_sets=[d_va],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        booster.save_model(str(out_dir / f"booster_h{h:02d}.txt"), num_iteration=booster.best_iteration)
    return out_dir


def worker_lgbm(src: str, stn: str) -> Dict[str, Any]:
    import lightgbm as lgb  # type: ignore
    import psutil  # type: ignore
    sys.path.insert(0, str(CLEAN_DIR))
    from run_lgbm_cpu_benchmark import build_features_from_tensors, build_lgbm_features  # noqa: E402

    model_dir = ONNX_DIR / f"lgbm_{src.lower()}_{stn}"
    z = np.load(FROZEN_PREP / src / f"{stn}.npz")
    history = z["history"].astype(np.float32)
    future_16 = z["future_16"].astype(np.float32)
    origins = z["origins"].astype(np.int64)
    split_te = z["split_test"].astype(np.int64)
    x_te, _ = build_lgbm_features(history, future_16, split_te, origins)
    te_orgs = origins[split_te]
    in_off = np.arange(-LOOKBACK, 0)
    h_te_win = history[te_orgs[:, None] + in_off, :]
    f_te_16 = future_16[split_te]

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 ** 2)

    boosters = [lgb.Booster(model_file=str(model_dir / f"booster_h{h:02d}.txt")) for h in range(HORIZON)]
    rss_after_load_mb = proc.memory_info().rss / (1024.0 ** 2)
    total_kb = sum((model_dir / f"booster_h{h:02d}.txt").stat().st_size for h in range(HORIZON)) / 1024.0

    def _pure_predict(x_in: np.ndarray) -> np.ndarray:
        out = np.empty((x_in.shape[0], HORIZON), dtype=np.float64)
        for h in range(HORIZON):
            out[:, h] = boosters[h].predict(x_in, num_threads=1)
        return out

    def _e2e_predict(hw: np.ndarray, fw: np.ndarray) -> np.ndarray:
        xf = build_features_from_tensors(hw, fw)
        return _pure_predict(xf)

    t_pure_b1 = time_fn(lambda: _pure_predict(x_te[:1]))
    t_pure_b64 = time_fn(lambda: _pure_predict(x_te[:64]))
    t_e2e_b1 = time_fn(lambda: _e2e_predict(h_te_win[:1], f_te_16[:1]))
    t_e2e_b64 = time_fn(lambda: _e2e_predict(h_te_win[:64], f_te_16[:64]))
    rss_peak_mb = proc.memory_info().rss / (1024.0 ** 2)

    return {
        "engine": f"lightgbm {lgb.__version__}",
        "source": src,
        "station": stn,
        "serialized_text_kb": total_kb,
        "rss_before_load_mb": rss_before_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "rss_load_delta_mb": rss_after_load_mb - rss_before_mb,
        "rss_after_infer_mb": rss_peak_mb,
        "B1_pure": t_pure_b1,
        "B64_pure": t_pure_b64,
        "B1_e2e": t_e2e_b1,
        "B64_e2e": t_e2e_b64,
    }


def run_isolated(kind: str, src: str, stn: str) -> Dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", kind, "--src", src, "--stn", stn]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("onnx", "lgbm"), default=None)
    parser.add_argument("--src", default="PVOD")
    parser.add_argument("--stn", default="station00")
    args = parser.parse_args()

    if args.worker == "onnx":
        print(json.dumps(worker_onnx(args.src)))
        return 0
    if args.worker == "lgbm":
        print(json.dumps(worker_lgbm(args.src, args.stn)))
        return 0

    dpf_fp32_kb = {"PVOD": 8885 * 4 / 1024.0, "SolarDB": 10164 * 4 / 1024.0}
    targets = [("PVOD", "station00"), ("SolarDB", "pp1")]

    for src, stn in targets:
        prepare_lgbm_saved_boosters(src, stn)

    records: List[Dict[str, Any]] = []
    n_stations_dispatch = 10000
    batches_b64 = int(np.ceil(n_stations_dispatch / 64.0))  # 157 batches
    window_sec = 900.0  # 15 minutes

    for src, stn in targets:
        ort_res = run_isolated("onnx", src, stn)
        lgb_res = run_isolated("lgbm", src, stn)

        t_ort_10k_sec = batches_b64 * ort_res["B64"]["med_ms"] / 1000.0
        t_lgb_pure_10k_sec = batches_b64 * lgb_res["B64_pure"]["med_ms"] / 1000.0
        t_lgb_e2e_10k_sec = batches_b64 * lgb_res["B64_e2e"]["med_ms"] / 1000.0

        rec = {
            "source": src,
            "station": stn,
            "dpf_fp32_weights_kb": dpf_fp32_kb[src],
            "onnx_folded1": ort_res,
            "lightgbm_16boosters": lgb_res,
            "dispatch_10k_stations_15m_window": {
                "n_stations": n_stations_dispatch,
                "batches_b64": batches_b64,
                "window_sec": window_sec,
                "storage_gb": {
                    "dpf_fp32_weights_gb": n_stations_dispatch * dpf_fp32_kb[src] / (1024.0 ** 2),
                    "dpf_onnx_gb": n_stations_dispatch * ort_res["onnx_file_kb"] / (1024.0 ** 2),
                    "lgbm_text_gb": n_stations_dispatch * lgb_res["serialized_text_kb"] / (1024.0 ** 2),
                    "storage_ratio_lgb_over_onnx": lgb_res["serialized_text_kb"] / ort_res["onnx_file_kb"],
                },
                "single_core_cpu_forward_sec": {
                    "dpf_onnx_sec": t_ort_10k_sec,
                    "dpf_onnx_window_pct": 100.0 * t_ort_10k_sec / window_sec,
                    "lgbm_pure_sec": t_lgb_pure_10k_sec,
                    "lgbm_pure_window_pct": 100.0 * t_lgb_pure_10k_sec / window_sec,
                    "lgbm_e2e_sec": t_lgb_e2e_10k_sec,
                    "lgbm_e2e_window_pct": 100.0 * t_lgb_e2e_10k_sec / window_sec,
                },
                "speedup_ort_over_lgb_b1_pure": lgb_res["B1_pure"]["med_ms"] / ort_res["B1"]["med_ms"],
                "speedup_ort_over_lgb_b64_pure": lgb_res["B64_pure"]["med_ms"] / ort_res["B64"]["med_ms"],
                "speedup_ort_over_lgb_b64_e2e": lgb_res["B64_e2e"]["med_ms"] / ort_res["B64"]["med_ms"],
            },
        }
        records.append(rec)

    out = {
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": "Intel Core i5-1135G7 @ 2.40GHz",
            "threads": 1,
            "timing_protocol": "3 rounds x (20 warmup + 200 reps) median, isolated subprocess RSS",
        },
        "records": records,
    }
    out_path = RESULTS / "epsr_onnx_and_budget.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== EPSR Task 5: ONNX Runtime vs LightGBM Single-Thread CPU & 10,000-Station Budget ===")
    for r in records:
        o = r["onnx_folded1"]
        l = r["lightgbm_16boosters"]
        d = r["dispatch_10k_stations_15m_window"]
        print(
            f"[{r['source']}/{r['station']}] ORT Folded-1: file={o['onnx_file_kb']:.1f} KB, "
            f"max_diff={o['max_abs_diff_vs_pytorch_b64']:.2e}, B1={o['B1']['med_ms']:.4f} ms, "
            f"B64={o['B64']['med_ms']:.4f} ms, RSS={o['rss_after_infer_mb']:.1f} MB (delta +{o['rss_load_delta_mb']:.1f} MB)"
        )
        print(
            f"   LightGBM 16x: file={l['serialized_text_kb']:.1f} KB, B1_pure={l['B1_pure']['med_ms']:.4f} ms, "
            f"B64_pure={l['B64_pure']['med_ms']:.4f} ms (e2e {l['B64_e2e']['med_ms']:.4f} ms), "
            f"RSS={l['rss_after_infer_mb']:.1f} MB (delta +{l['rss_load_delta_mb']:.1f} MB)"
        )
        print(
            f"   10k Stations (900s): storage ORT={d['storage_gb']['dpf_onnx_gb']:.3f} GB vs LGB={d['storage_gb']['lgbm_text_gb']:.2f} GB "
            f"({d['storage_gb']['storage_ratio_lgb_over_onnx']:.1f}x) | "
            f"1-core forward: ORT={d['single_core_cpu_forward_sec']['dpf_onnx_sec']:.4f}s ({d['single_core_cpu_forward_sec']['dpf_onnx_window_pct']:.4f}%) "
            f"vs LGB pure={d['single_core_cpu_forward_sec']['lgbm_pure_sec']:.4f}s (e2e {d['single_core_cpu_forward_sec']['lgbm_e2e_sec']:.4f}s) | "
            f"B64 ORT speedup: {d['speedup_ort_over_lgb_b64_pure']:.2f}x (pure), {d['speedup_ort_over_lgb_b64_e2e']:.2f}x (e2e)"
        )
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
