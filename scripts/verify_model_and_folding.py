# -*- coding: utf-8 -*-
"""Zero-data verification for DPF-Net parameter counts, MACs, and exact FP64 affine folding."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dpf_net import (  # noqa: E402
    ABLATIONS,
    EXPECTED_PARAMS,
    DPFNet,
    FoldedDPFNet1,
    FoldedDPFNet2Proj,
    count_macs,
    count_params,
)


def main() -> int:
    configs = {
        "PVOD": (14, 7),
        "SolarDB": (13, 12),
    }

    for src, (hc, fc) in configs.items():
        print(f"=== {src} (C={hc}, F={fc}) ===")
        for ab in ABLATIONS:
            m = DPFNet(hc, fc, ablation=ab)
            n_params = count_params(m)
            expected = EXPECTED_PARAMS[src][ab]
            assert n_params == expected, f"{src}/{ab}: got {n_params}, expected {expected}"
        macs = count_macs(hc, fc, ablation="none")
        print(f"  All {len(ABLATIONS)} parameter counts verified (main={EXPECTED_PARAMS[src]['none']:,}, total MACs={macs['total_macs']:,}).")

        torch.manual_seed(2026)
        raw64 = DPFNet(hc, fc).double().eval()
        f1_64 = FoldedDPFNet1(raw64).eval()
        f2_64 = FoldedDPFNet2Proj(raw64).eval()

        hx = torch.randn(16, 96, hc, dtype=torch.float64)
        fx = torch.randn(16, 16, fc, dtype=torch.float64)
        with torch.no_grad():
            y_ref = raw64(hx, fx)
            y_f1 = f1_64(hx, fx)
            y_f2 = f2_64(hx, fx)
            diff_f1 = float((y_ref - y_f1).abs().max().item())
            diff_f2 = float((y_ref - y_f2).abs().max().item())

        assert diff_f1 < 1e-14, f"{src} Folded-1 FP64 diff too large: {diff_f1}"
        assert diff_f2 < 1e-14, f"{src} Folded-2Proj FP64 diff too large: {diff_f2}"
        print(f"  FP64 folding parity: Folded-1 max_diff={diff_f1:.3e}, Folded-2Proj max_diff={diff_f2:.3e}")

    print("ALL MODEL & FOLDING CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
