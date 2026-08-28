#!/usr/bin/env python3
"""Convert the official YOLOv8n-Pose ONNX model to hybrid INT8 RKNN for RK3588."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import onnx
from rknn.api import RKNN


HYBRID_STARTS = [
    "/model.22/cv4.0/cv4.0.0/act/Mul_output_0",
    "/model.22/cv4.1/cv4.1.0/act/Mul_output_0",
    "/model.22/cv4.2/cv4.2.0/act/Mul_output_0",
]
RAW_KEYPOINT_OUTPUTS = [
    "/model.22/cv4.0/cv4.0.2/Conv_output_0",
    "/model.22/cv4.1/cv4.1.2/Conv_output_0",
    "/model.22/cv4.2/cv4.2.2/Conv_output_0",
]
DECODED_KEYPOINT_OUTPUT = "/model.22/Concat_6_output_0"


def check(result: int, operation: str) -> None:
    if result != 0:
        raise RuntimeError(f"{operation} failed with RKNN status {result}")


def hybrid_ranges(model_path: Path) -> tuple[str, list[list[str]]]:
    model = onnx.load(model_path, load_external_data=False)
    outputs = [value.name for value in model.graph.output]
    if outputs[-3:] == RAW_KEYPOINT_OUTPUTS:
        return "raw cv4", [list(pair) for pair in zip(HYBRID_STARTS, RAW_KEYPOINT_OUTPUTS)]
    if outputs[-1:] == [DECODED_KEYPOINT_OUTPUT]:
        return "decoded", [[start, DECODED_KEYPOINT_OUTPUT] for start in HYBRID_STARTS]
    raise ValueError(f"unsupported YOLOv8-Pose outputs: {outputs}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.onnx = args.onnx.resolve()
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_mode, protected_ranges = hybrid_ranges(args.onnx)
    print(f"keypoint output mode: {output_mode}")

    rknn = RKNN(verbose=True)
    try:
        check(rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform="rk3588",
        ), "config")
        check(rknn.load_onnx(model=str(args.onnx)), "load_onnx")
        # RKNN resolves image paths in the dataset file against the current
        # working directory. Run beside the list so Rockchip's `./subset/...`
        # entries work identically on the host and in a mounted container.
        working_directory = args.dataset.parent
        os.chdir(working_directory)
        check(rknn.hybrid_quantization_step1(
            dataset=str(args.dataset),
            proposal=False,
            custom_hybrid=protected_ranges,
        ), "hybrid_quantization_step1")
        stem = args.onnx.stem
        check(rknn.hybrid_quantization_step2(
            model_input=f"{stem}.model",
            data_input=f"{stem}.data",
            model_quantization_cfg=f"{stem}.quantization.cfg",
        ), "hybrid_quantization_step2")
        check(rknn.export_rknn(str(args.output)), "export_rknn")
        print(f"RKNN model exported to {args.output}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
