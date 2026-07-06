"""Generates a tiny ONNX model for testing the runtime.

Output is a single detection (cx, cy, w, h, score) for one anchor.
Run once to create test fixture: python -m tests.fixtures.dummy_model
"""
import os
import numpy as np
import onnx
from onnx import helper, TensorProto


def build_dummy_model() -> onnx.ModelProto:
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 8400])

    conv1_w = helper.make_tensor(
        "conv1_w", TensorProto.FLOAT, [16, 3, 3, 3],
        np.zeros((16, 3, 3, 3), dtype=np.float32).tobytes(),
        raw=True,
    )
    conv1_b = helper.make_tensor(
        "conv1_b", TensorProto.FLOAT, [16],
        np.zeros(16, dtype=np.float32).tobytes(),
        raw=True,
    )

    # After Conv stride=8 on 640x640 input: shape [1, 16, 80, 80] = [1, 16, 6400]
    # Reshape to [1, 16, 6400] (identity-ish), then MatMul applies per-channel
    # To keep it simple, use a GlobalAveragePool to reduce to [1, 16, 1, 1]
    reshape_shape = helper.make_tensor(
        "reshape_shape", TensorProto.INT64, [2],
        np.array([1, 16], dtype=np.int64).tobytes(),
        raw=True,
    )

    matmul_w = helper.make_tensor(
        "matmul_w", TensorProto.FLOAT, [16, 42000],
        np.zeros((16, 42000), dtype=np.float32).tobytes(),
        raw=True,
    )

    # Reshape matmul [1, 42000] -> [1, 5, 8400]
    reshape2_shape = helper.make_tensor(
        "reshape2_shape", TensorProto.INT64, [3],
        np.array([1, 5, 8400], dtype=np.int64).tobytes(),
        raw=True,
    )

    nodes = [
        helper.make_node("Conv", ["images", "conv1_w", "conv1_b"], ["conv1_out"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[8, 8]),
        helper.make_node("Relu", ["conv1_out"], ["relu_out"]),
        helper.make_node("ReduceMean", ["relu_out"], ["pool_out"], axes=[2, 3], keepdims=0),
        helper.make_node("Reshape", ["pool_out", "reshape_shape"], ["flat"]),
        helper.make_node("MatMul", ["flat", "matmul_w"], ["mm_out"]),
        helper.make_node("Reshape", ["mm_out", "reshape2_shape"], ["output0"]),
    ]

    graph = helper.make_graph(nodes, "dummy", [inp], [out],
                              initializer=[conv1_w, conv1_b, reshape_shape, matmul_w,
                                            reshape2_shape])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "dummy.onnx")
    model = build_dummy_model()
    onnx.save(model, out_path)
    print(f"Saved: {out_path}")