"""Nhận ra ảnh không có cây trước khi gọi tên bệnh.

Mô hình 16 lớp luôn phải chọn một lớp, nên đưa ảnh con chó vào nó vẫn trả về một bệnh. Điều tệ hơn là nó tỏ ra chắc:
trên 1.000 ảnh ImageNet (mỗi lớp một ảnh: chó, giày, máy cát-xét...) thì gần một nửa vượt ngưỡng kết luận. Xác suất cao
nhất, năng lượng hay góc với trọng số lớp cuối đều không tách được hai nhóm, vì tầng cuối đã bị ép về đúng 16 hướng.

Tầng giữa thì chưa: nó vẫn giữ những gì ConvNeXt học được từ ImageNet về vật thể nói chung. Một hồi quy logistic trên
đặc trưng gộp trung bình của tầng 3 (384 chiều) và tầng 4 (768 chiều) là đủ để trả lời "trong ảnh có cây không".
Mô hình phải tính các đặc trưng này trong mọi trường hợp, nên câu hỏi thêm không làm ứng dụng chậm đi.

Đầu này được lưu thành một mảnh ONNX vài KB, chỉ có nút và trọng số của riêng nó. Tệp ONNX là một thông điệp protobuf,
mà hai thông điệp cùng loại nối byte với nhau thì được đọc thành một thông điệp gộp, nên ``mô hình + mảnh`` là một mô
hình hoàn chỉnh. Tệp trọng số 56 MB vì thế không đổi một byte nào.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MID_NODE = "/stages/stages.2/blocks/blocks.8/Add_output_0"            # [B, 384, 20, 20]
TOP_NODE = "/head/global_pool/pool/GlobalAveragePool_output_0"        # [B, 768, 1, 1], đã gộp sẵn
FEATURES = 384 + 768
OUTPUT = "scope"


@dataclass(frozen=True)
class Head:
    """``điểm = đặc trưng . weight + bias``; điểm dương nghĩa là ảnh giống ảnh có cây."""

    weight: np.ndarray      # [1152]
    bias: float

    def score(self, features: np.ndarray) -> np.ndarray:
        return features @ self.weight + self.bias


def _patch(final_nodes: list, initializers: list, output) -> bytes:
    import onnx
    from onnx import helper

    graph = onnx.GraphProto()
    graph.node.extend([
        helper.make_node("GlobalAveragePool", [MID_NODE], ["scope_mid"]),
        helper.make_node("Flatten", ["scope_mid"], ["scope_mid_flat"]),
        helper.make_node("Flatten", [TOP_NODE], ["scope_top_flat"]),
        helper.make_node("Concat", ["scope_mid_flat", "scope_top_flat"], ["scope_features"], axis=1),
        *final_nodes,
    ])
    graph.initializer.extend(initializers)
    graph.output.append(output)
    model = onnx.ModelProto()
    model.graph.CopyFrom(graph)
    return model.SerializeToString()


def head_patch(head: Head) -> bytes:
    """Mảnh ONNX thêm đầu ra ``scope`` ``[B, 1]`` vào mô hình đang dùng."""
    from onnx import TensorProto, helper, numpy_helper

    return _patch(
        [helper.make_node("Gemm", ["scope_features", "scope_weight", "scope_bias"], [OUTPUT])],
        [numpy_helper.from_array(head.weight.astype(np.float32).reshape(-1, 1), "scope_weight"),
         numpy_helper.from_array(np.array([head.bias], dtype=np.float32), "scope_bias")],
        helper.make_tensor_value_info(OUTPUT, TensorProto.FLOAT, ["batch", 1]),
    )


def read_head(path: Path) -> Head:
    """Đọc lại trọng số từ mảnh đã ghi."""
    import onnx
    from onnx import numpy_helper

    values = {item.name: numpy_helper.to_array(item) for item in onnx.load(str(path)).graph.initializer}
    return Head(values["scope_weight"].ravel(), float(values["scope_bias"][0]))


def feature_patch() -> bytes:
    """Mảnh ONNX chỉ mở các đặc trưng ra ngoài, dùng khi huấn luyện."""
    from onnx import TensorProto, helper

    return _patch([], [], helper.make_tensor_value_info("scope_features", TensorProto.FLOAT, ["batch", FEATURES]))


def feature_session(model_path: Path, threads: int = 4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(model_path.read_bytes() + feature_patch(), options, providers=["CPUExecutionProvider"])


def fit_head(
    positive: np.ndarray, negative: np.ndarray, weights: np.ndarray | None = None, strength: float = 0.01
) -> Head:
    """Hồi quy logistic trên đặc trưng đã chuẩn hóa; phép chuẩn hóa được gộp luôn vào trọng số.

    ``weights``: trọng số từng ảnh có cây. Hai phía được cân bằng nên số ảnh nhiều ít không làm lệch ngưỡng.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    features = np.vstack([positive, negative])
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    sample = np.r_[np.ones(len(positive)) if weights is None else weights, np.ones(len(negative))]
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=strength, max_iter=3000, class_weight="balanced")
    model.fit(scaler.transform(features), labels, sample_weight=sample)
    weight = model.coef_[0] / scaler.scale_
    return Head(weight, float(model.intercept_[0] - (weight * scaler.mean_).sum()))


def split_sheet(sheet: np.ndarray, min_side: int = 120) -> list[np.ndarray]:
    """Cắt một tờ ảnh ghép thành từng ảnh: chia đệ quy theo các dải chỉ có màu nền."""
    level = (sheet >> 3).astype(np.int32)                                   # 32 mức mỗi kênh
    common = int(np.bincount((level[..., 0] << 10 | level[..., 1] << 5 | level[..., 2]).ravel()).argmax())
    background = np.array([common >> 10, common >> 5 & 31, common & 31], dtype=np.int16) * 8 + 4
    content = np.abs(sheet.astype(np.int16) - background).max(axis=2) > 14
    pieces: list[np.ndarray] = []

    def cut(top: int, bottom: int, left: int, right: int) -> None:
        for axis in (0, 1):
            filled = content[top:bottom, left:right].mean(axis=1 - axis) >= 0.02
            edges = np.flatnonzero(np.diff(np.r_[False, filled, False]))
            runs = [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= 8]
            if not runs:                                                     # mảnh chỉ có màu nền
                return
            if len(runs) > 1 or runs[0][0] > 2 or runs[-1][1] < len(filled) - 2:
                for a, b in runs:
                    cut(*((top + a, top + b, left, right) if axis == 0 else (top, bottom, left + a, left + b)))
                return
        if bottom - top >= min_side and right - left >= min_side:
            pieces.append(sheet[top:bottom, left:right])

    cut(0, sheet.shape[0], 0, sheet.shape[1])
    return pieces


def read_bgr(path: Path) -> np.ndarray | None:
    """Đọc ảnh bằng OpenCV nhưng chịu được đường dẫn có dấu trên Windows."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
