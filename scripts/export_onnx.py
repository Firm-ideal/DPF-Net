# -*- coding: utf-8 -*-
"""Export Folded-1 DPF-Net to ONNX (opset 14, dynamic batch axis)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dpf_net import DPFNet, FoldedDPFNet1, HORIZON, LOOKBACK  # noqa: E402

DATASET_DIMS = {
    "pvod": (14, 7),
    "pvod_nolmd": (8, 7),
    "solardb": (13, 12),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASET_DIMS), default="pvod")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional trained state_dict / checkpoint .pt")
    parser.add_argument("--out", type=Path, default=Path("dpf_folded1.onnx"))
    parser.add_argument("--opset", type=int, default=14)
    args = parser.parse_args()

    hc, fc = DATASET_DIMS[args.dataset]
    raw = DPFNet(hc, fc).float().eval()
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        raw.load_state_dict(state)

    folded = FoldedDPFNet1(raw).eval().cpu().float()
    dummy_x = torch.randn(1, LOOKBACK, hc, dtype=torch.float32)
    dummy_w = torch.randn(1, HORIZON, fc, dtype=torch.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        folded,
        (dummy_x, dummy_w),
        str(args.out),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["hist_x", "fut_w"],
        output_names=["pred_y"],
        dynamic_axes={"hist_x": {0: "batch"}, "fut_w": {0: "batch"}, "pred_y": {0: "batch"}},
    )
    print(f"Exported {args.dataset} Folded-1 ONNX -> {args.out} ({args.out.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
