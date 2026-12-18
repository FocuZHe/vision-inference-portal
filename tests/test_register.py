import hashlib
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from serving.register import IMAGE_SIZE, register


def make_onnx(path, batch=1, channels=5):
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [batch, 3, IMAGE_SIZE, IMAGE_SIZE])
    result = np.zeros((batch, channels, 20), np.float32)
    y = helper.make_tensor_value_info("boxes", TensorProto.FLOAT, list(result.shape))
    node = helper.make_node("Constant", [], ["boxes"], value=numpy_helper.from_array(result))
    model = helper.make_model(helper.make_graph([node], "synthetic", [x], [y]),
                              opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())


def test_register_and_reject_incompatible_batch(tmp_path):
    directory = tmp_path / "artifacts/onnx"
    single = directory / "demo-fp32.onnx"
    batch = directory / "demo-batch-fp32.onnx"
    make_onnx(single)
    make_onnx(batch, 8)
    register("demo", root=tmp_path)
    registry = tmp_path / "artifacts/registry/models.json"
    before = registry.read_bytes()
    [record] = json.loads(before)["models"]
    assert record["role"] == "active"
    assert record["sha256"] == hashlib.sha256(single.read_bytes()).hexdigest()
    make_onnx(batch, 8, 6)
    with pytest.raises(ValueError, match="single-class"):
        register("demo", root=tmp_path)
    assert registry.read_bytes() == before
