#!/usr/bin/env python3
"""Verify sparse CPU keypoint decoding against the original ONNX graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


def decode_raw_keypoints(raw_outputs: list[np.ndarray], width: int, height: int) -> np.ndarray:
    decoded_scales = []
    for output in raw_outputs:
        if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] != 51:
            raise ValueError(f"unexpected raw keypoint shape: {output.shape}")
        grid_height, grid_width = output.shape[2:]
        values = output.reshape(1, 17, 3, grid_height * grid_width).copy()
        grid_y, grid_x = np.meshgrid(
            np.arange(grid_height, dtype=np.float32),
            np.arange(grid_width, dtype=np.float32),
            indexing="ij",
        )
        values[:, :, 0, :] = (
            values[:, :, 0, :] * 2.0 + grid_x.reshape(1, 1, -1)
        ) * (width / grid_width)
        values[:, :, 1, :] = (
            values[:, :, 1, :] * 2.0 + grid_y.reshape(1, 1, -1)
        ) * (height / grid_height)
        values[:, :, 2, :] = 1.0 / (1.0 + np.exp(-values[:, :, 2, :]))
        decoded_scales.append(values)
    return np.concatenate(decoded_scales, axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("decoded_model", type=Path)
    parser.add_argument("raw_model", type=Path)
    args = parser.parse_args()

    providers = ["CPUExecutionProvider"]
    decoded_session = ort.InferenceSession(str(args.decoded_model.resolve()), providers=providers)
    raw_session = ort.InferenceSession(str(args.raw_model.resolve()), providers=providers)
    decoded_input = decoded_session.get_inputs()[0]
    raw_input = raw_session.get_inputs()[0]
    if decoded_input.name != raw_input.name or decoded_input.shape != raw_input.shape:
        raise ValueError("model input definitions differ")

    rng = np.random.default_rng(20260821)
    input_tensor = rng.random((1, 3, 640, 640), dtype=np.float32)
    decoded_outputs = decoded_session.run(None, {decoded_input.name: input_tensor})
    raw_outputs = raw_session.run(None, {raw_input.name: input_tensor})

    if len(decoded_outputs) != 4 or len(raw_outputs) != 6:
        raise ValueError(
            f"expected 4 decoded and 6 raw outputs, got {len(decoded_outputs)} and {len(raw_outputs)}"
        )
    for index in range(3):
        np.testing.assert_allclose(raw_outputs[index], decoded_outputs[index], rtol=0.0, atol=0.0)

    cpu_decoded = decode_raw_keypoints(raw_outputs[3:], 640, 640)
    difference = np.abs(cpu_decoded - decoded_outputs[3])
    maximum = float(difference.max())
    mean = float(difference.mean())
    np.testing.assert_allclose(cpu_decoded, decoded_outputs[3], rtol=1e-6, atol=1e-5)
    print(f"detection outputs: bit-exact")
    print(f"keypoint max_abs_error={maximum:.9g} mean_abs_error={mean:.9g}")


if __name__ == "__main__":
    main()
