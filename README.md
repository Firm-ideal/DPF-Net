# DPF-Net: Decoupled Projection-Fusion Network for 4-Hour-Ahead Photovoltaic Power Forecasting

Official code and verified experiment summaries for **DPF-Net** (*Decoupled Projection-Fusion Network*), a compact (~8.9k–10.2k parameters), gate-free architecture designed for 15-minute-resolution, 4-hour-ahead ($h=1\dots 16$) photovoltaic power forecasting under constrained single-station training histories.

## Key Architectural & Empirical Highlights

- **Compact Decoupled Architecture**: Combines shared 25-point replicate-edge moving-average (`MA25`) decomposition, prediction-space projection ($96 \to 16$), an isolated power–NWP affine core + 64-unit GELU hidden residual, and a signed historical weather context branch routed through an 8-unit bottleneck (`8,885` params on PVOD; `10,164` params on SolarDB).
- **Regime-Dependent Accuracy vs. Capacity**:
  - **SolarDB** (hourly-updated NWP, 3 core + 5 extended stations): Macro $\mathrm{MSE}_z = 0.1370$ (`nRMSE = 6.92%`, `Skill_24h = +36.67%`), cutting $\mathrm{MSE}_z$ by 16.13%–38.43% relative to five primary neural baselines (`TiDE (h=16)`, `TSMixerX`, `iTransformer`, `Cross-Unet`, `TimeMixer`) and outperforming `TiDE (h=64)` and full-information Ridge/MLP controls, while remaining the top neural model in 5-station and 4-fold retrospective rolling evaluations.
  - **PVOD** (daily-initialized WRF, 10 stations): Matches compact `TiDE (h=16)` (`0.1511` vs. `0.1531`, `nRMSE = 7.69%`, `Skill_24h = +39.50%`) with fewer than half the parameters (`8,885` vs. `21,288`) and ~1.8× NVIDIA L4 throughput (with compact TiDE slightly ahead under `96+16` window filtering and 4-fold rolling). When all six on-site meteorological sensors are removed (`C=8, F=7`, retaining historical AC power telemetry), macro $\mathrm{MSE}_z$ increases by `+1.04%` (`0.1527` vs. TiDE `0.1546`, `5/10` station wins).
- **Retrospective Conformal Intervals & NWP Perturbations**: In retrospective daytime Split Conformal evaluation (80%/90% nominal coverage), achieves the lowest `nWinkler` score across all four benchmark settings against `TiDE (h=16)` and `LightGBM` (`36.35%/47.87%` on PVOD with ~3 pp empirical under-coverage; `32.83%/41.67%` on SolarDB), while LightGBM leads in 1-h ramp F1. On SolarDB, perturbed $\mathrm{MSE}_z$ (`0.1403–0.1499`) stays below unperturbed TiDE even under $\sigma=0.3$ Gaussian NWP noise or $\pm 30\text{ min}$ phase shifts.
- **Exact Inference-Time Affine Folding (`Folded-1`) & ONNX Efficiency**: Algebraically folds `MA25` into a single `96 -> 16` linear projection (`FP64` max discrepancy $\le 8.88 \times 10^{-16}$). Single-thread CPU `onnxruntime` inference on a representative plant model achieves **0.158–0.178 ms** at Batch-64 (**35.17–36.14×** faster than 16-booster `LightGBM` pure forward passes) with **34.2–39.2 KiB** ONNX files and **43.7 MiB** post-inference process RSS (compared with 86.9–100.8 MiB for LightGBM).

## Repository Structure

```text
dpf_net_release/
├── dpf_net/
│   ├── __init__.py                    # Public API exports
│   ├── model.py                       # DPFNet architecture, 5 ablations, param & MAC counters
│   └── folding.py                     # Exact Folded-1 and Folded-2Proj affine transformations
├── scripts/
│   ├── verify_model_and_folding.py    # Zero-data check: param counts, FP64 folding equivalence, MACs
│   ├── eval_conformal_ramps.py        # Standalone float64 daytime Split Conformal & ramp/tail metrics
│   ├── export_onnx.py                 # Export Folded-1 DPF-Net to ONNX (opset 14, dynamic batch)
│   ├── run_colab_p1_p2_revision.py    # Full-info baselines, polarity weights, sensitivity, Solar5, rolling
│   ├── run_colab_supplement.py   # Daytime Split Conformal (80%/90%), No-LMD PVOD, future-NWP perturbations
│   ├── run_local_ramps_and_tails.py # 15m/1h ramp event POD/FAR/F1 and daytime P95/P99 tail errors
│   └── run_onnx_and_budget.py    # Single-thread ONNX vs LightGBM latency, RSS memory & throughput scaling
├── exported_onnx/
│   ├── dpf_folded1_pvod.onnx          # Exported Folded-1 ONNX graph (PVOD: C=14, F=7, 34.2 KiB)
│   ├── dpf_folded1_solardb.onnx       # Exported Folded-1 ONNX graph (SolarDB: C=13, F=12, 39.2 KiB)
│   └── export_manifest.json           # ONNX export & PyTorch numerical parity manifest
├── results/                           # Verified machine-readable JSON summaries across all experiments (23 files)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Scope & Quick Verification (No External Dataset Required)

This repository and the companion supplementary archive (`dpf_net_release.zip`) provide the reference PyTorch implementation, zero-data parameter and FP64 affine-folding unit tests, synthetic-input conformal and ramp evaluation utilities (`scripts/eval_conformal_ramps.py`), exported Folded-1 ONNX models, reference training/benchmark scripts, and 23 verified machine-readable experiment summary JSON files under `results/`. The zero-data folding verification (`scripts/verify_model_and_folding.py`) and synthetic-input conformal/ramp checks run standalone; the full training and dataset-level ONNX vs. LightGBM latency runners (`scripts/run_colab_*.py`, `scripts/run_onnx_and_budget.py`) are provided as reference source code that depend on the original project directory layout, preprocessed `.npz` station inputs, and helper feature modules not bundled here (downloading the public PVOD and SolarDB datasets alone is not sufficient to run those benchmark scripts without recreating the preprocessing pipeline and directory layout).

Verify exact parameter counts (`8,885` / `10,164` and all ablations), `FP64` exact equivalence of `FoldedDPFNet1` and `FoldedDPFNet2Proj` (`max_abs_diff < 1e-14`), and MAC counts without external data:

```bash
python scripts/verify_model_and_folding.py
```

Export an ONNX (`Folded-1`, opset 14) graph for structure or latency benchmarking:

```bash
python scripts/export_onnx.py --dataset pvod --out dpf_folded1_pvod.onnx
```

## Public Benchmark Datasets

Both benchmark datasets used in this work are publicly available from their original authors:

1. **PVOD (v1.0)**: Yao, T., Wang, J., Wu, H., Zhang, P., Li, S., Wang, Y., Chi, X., & Shi, M. (2021). *A photovoltaic power output dataset: Multi-source photovoltaic power output dataset with Python toolkit*. Solar Energy, 230, 122–130. DOI: [10.1016/j.solener.2021.09.050](https://doi.org/10.1016/j.solener.2021.09.050).
2. **SolarDB (Germany)**: Polášek, T., & Čadík, M. (2023). *Predicting Photovoltaic Power Production using High-Uncertainty Weather Forecasts*. Applied Energy, 339, 120989. DOI: [10.1016/j.apenergy.2023.120989](https://doi.org/10.1016/j.apenergy.2023.120989).

Place the preprocessed `.npz` / `.json` station bundles under `prepared/{PVOD,SolarDB}/` (or adjust `--bundle-zip` / paths in the runners under `scripts/`).

## Contact & License

- **Authors**: Shuang Xiong (`xiongshuang@stu.lnpu.edu.cn`) and Xiaohong Wang\* (`wangxiaohong@lnpu.edu.cn`, corresponding author), School of Artificial Intelligence and Software, Liaoning Petrochemical University.
- **License**: Released under the [MIT License](LICENSE).
