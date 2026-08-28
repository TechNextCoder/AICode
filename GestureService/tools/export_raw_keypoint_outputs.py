#!/usr/bin/env python3
"""Replace decoded YOLOv8-Pose keypoints with three raw cv4 tensors.

The input model must be the Rockchip-friendly YOLOv8-Pose ONNX graph. Its
three detection outputs are preserved. The decoded ``1x17x3x8400`` output is
replaced by ``1x51x80x80``, ``1x51x40x40`` and ``1x51x20x20`` outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import checker, utils


INPUT_NAME = "images"
DETECTION_OUTPUTS = [
    "/model.22/Concat_1_output_0",
    "/model.22/Concat_2_output_0",
    "/model.22/Concat_3_output_0",
]
DECODED_KEYPOINT_OUTPUT = "/model.22/Concat_6_output_0"
RAW_KEYPOINT_OUTPUTS = [
    "/model.22/cv4.0/cv4.0.2/Conv_output_0",
    "/model.22/cv4.1/cv4.1.2/Conv_output_0",
    "/model.22/cv4.2/cv4.2.2/Conv_output_0",
]
EXPECTED_RAW_SHAPES = [
    (1, 51, 80, 80),
    (1, 51, 40, 40),
    (1, 51, 20, 20),
]


def tensor_shape(value_info: onnx.ValueInfoProto) -> tuple[int, ...]:
    dimensions = value_info.type.tensor_type.shape.dim
    return tuple(dimension.dim_value for dimension in dimensions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Rockchip YOLOv8-Pose ONNX")
    parser.add_argument("output", type=Path, help="ONNX with raw cv4 outputs")
    args = parser.parse_args()

    source = args.input.resolve()
    destination = args.output.resolve()
    if source == destination:
        raise ValueError("input and output paths must differ")

    model = onnx.load(source, load_external_data=False)
    input_names = [value.name for value in model.graph.input]
    output_names = [value.name for value in model.graph.output]
    if INPUT_NAME not in input_names:
        raise ValueError(f"missing expected input {INPUT_NAME!r}: {input_names}")
    expected_outputs = DETECTION_OUTPUTS + [DECODED_KEYPOINT_OUTPUT]
    if output_names != expected_outputs:
        raise ValueError(
            "unexpected source outputs; use the Rockchip YOLOv8-Pose graph\n"
            f"expected: {expected_outputs}\nactual:   {output_names}"
        )

    produced_names = {name for node in model.graph.node for name in node.output}
    missing = [name for name in RAW_KEYPOINT_OUTPUTS if name not in produced_names]
    if missing:
        raise ValueError(f"raw cv4 tensors are missing: {missing}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    utils.extract_model(
        str(source),
        str(destination),
        [INPUT_NAME],
        DETECTION_OUTPUTS + RAW_KEYPOINT_OUTPUTS,
        check_model=True,
    )

    exported = onnx.load(destination, load_external_data=False)
    checker.check_model(exported)
    exported_outputs = [value.name for value in exported.graph.output]
    if exported_outputs != DETECTION_OUTPUTS + RAW_KEYPOINT_OUTPUTS:
        raise RuntimeError(f"unexpected exported outputs: {exported_outputs}")
    raw_shapes = [tensor_shape(value) for value in exported.graph.output[3:]]
    if raw_shapes != EXPECTED_RAW_SHAPES:
        raise RuntimeError(
            f"unexpected raw keypoint shapes: {raw_shapes}; "
            f"expected {EXPECTED_RAW_SHAPES}"
        )

    print(destination)
    for name, shape in zip(RAW_KEYPOINT_OUTPUTS, raw_shapes):
        print(f"  {name}: {'x'.join(map(str, shape))}")


if __name__ == "__main__":
    main()
