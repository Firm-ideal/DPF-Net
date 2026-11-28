# DPF-Net: Decoupled Projection-Fusion Network for 4-Hour-Ahead Photovoltaic Power Forecasting

Official code and verified experiment summaries for **DPF-Net** (*Decoupled Projection-Fusion Network*), a compact (~8.9k–10.2k parameters), gate-free architecture designed for 15-minute-resolution, 4-hour-ahead ($h=1\dots 16$) photovoltaic power forecasting under constrained single-station training histories.

## Key Architectural & Empirical Highlights

- **Compact Decoupled Architecture**: Combines shared 25-point replicate-edge moving-average (`MA25`) decomposition, prediction-space projection ($96 \to 16$), an isolated power–NWP affine core + 64-dim GELU residual, and a signed channel-polarity weather context branch routed through an 8-dim decoupled bottleneck (`8,885` params on PVOD; `10,164` params on SolarDB).
- **Strong Accuracy vs. Capacity Trade-off**:
  - **SolarDB** (hourly-updated high-uncertainty NWP, 3 core + 5 extended stations): Macro $\mathrm{MSE}_z = 0.1370$ (`nRMSE = 6.92%`, `Skill_24h = +36.67%`), outperforming TiDE (`h=16`/`h=64`), TSMixerX, iTransformer, Cross-Unet, TimeMixer, full-information Ridge, and MLP baselines, and remaining the top neural model across 5-station and 4-fold causal rolling evaluations.
  - **PVOD** (daily once-initialized WRF, 10 stations): Competitive with `TiDE (h=16)` (`0.1511` vs. `0.1531`, `nRMSE = 7.69%`, `Skill_24h = +39.50%`) with less than half the parameters (`8,885` vs. `21,288`) and ~1.8× NVIDIA L4 throughput; under **no-LMD (pure NWP, $C=8, F=7$)** distributed conditions, macro $\mathrm{MSE}_z$ increases by only `+1.04%` (`0.1527` vs. TiDE `0.1546`, `5/10` station wins).
- **Probabilistic Intervals & NWP Perturbation Robustness**: Achieves the lowest daytime `nWinkler` score across all four 80%/90% horizon-wise Split Conformal settings against `TiDE (h=16)` and `LightGBM` (`36.35%/47.87%` on PVOD; `32.83%/41.67%` on SolarDB), and stays below clean TiDE on SolarDB even under $\sigma=0.3$ Gaussian NWP noise or $\pm 30\text{ min}$ phase shifts.
- **Exact Inference-Time Affine Folding (`Folded-1`) & ONNX Deployment**: Algebraically folds `MA25` into a single `96 -> 16` linear map (`FP64` max diff $\le 8.88 \times 10^{-16}$). Single-thread CPU `onnxruntime` inference achieves **0.16–0.18 ms** at Batch-64 (**35.17–36.14×** faster than 16-booster `LightGBM` pure forward), **34.2–39.2 KB** ONNX footprint (**43.7 MB** process RSS), and **0.025–0.028 s** single-core forward time for **10,000 stations** (0.0028%–0.0031% of a 15-minute dispatch window).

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
│   ├── run_colab_p1_p2_revision.py    # Full-info baselines, polarity weights, sensitivity, Solar5, causal rolling
│   ├── run_colab_epsr_supplement.py   # Daytime Split Conformal (80%/90%), No-LMD PVOD, future-NWP perturbations
│   ├── run_epsr_local_ramps_and_tails.py # 15m/1h ramp event POD/FAR/F1 and daytime P95/P99 tail errors
│   └── run_epsr_onnx_and_budget.py    # Single-thread ONNX vs LightGBM latency, RSS memory & 10k-station budget
├── exported_onnx/
│   ├── dpf_folded1_pvod.onnx          # Exported Folded-1 ONNX graph (PVOD: C=14, F=7, 34.2 KB)
│   ├── dpf_folded1_solardb.onnx       # Exported Folded-1 ONNX graph (SolarDB: C=13, F=12, 39.2 KB)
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

## Quick Verification (No External Dataset Required)

Verify exact parameter counts (`8,885` / `10,164` and all ablations), `FP64` exact equivalence of `FoldedDPFNet1` and `FoldedDPFNet2Proj` (`max_abs_diff < 1e-14`), and MAC counts:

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

- **Author**: Shuang Xiong (Liaoning Petrochemical University), `xiongshuang@stu.ldpu.edu.cn`
- **License**: Released under the [MIT License](LICENSE).
