"""Xuất mô hình đã huấn luyện sang ONNX để ứng dụng web chạy bằng onnxruntime, không cần PyTorch.

Đồ thị nhận ảnh ``[B, 3, S, S]`` kiểu float32 trong [0, 1] (kênh RGB) và trả về hai đầu ra:

- ``logits`` ``[B, K]``: điểm của K lớp, chưa chia nhiệt độ;
- ``class_map`` ``[B, K, h, w]``: điểm của từng lớp tại từng ô của bản đồ đặc trưng cuối, dùng để vẽ vùng ảnh
  đã kéo dự đoán về phía một lớp.

Chuẩn hóa theo trung bình / độ lệch chuẩn nằm ngay trong đồ thị, nên phía ứng dụng chỉ phải đổi kích thước ảnh.

Về ``class_map``: với ConvNeXt, đầu phân loại là *gộp trung bình -> LayerNorm -> tuyến tính*. Bản đồ ở đây áp
LayerNorm và lớp tuyến tính lên từng ô trước khi gộp, nên trung bình của nó chỉ xấp xỉ logit (LayerNorm không
tuyến tính). Nó là công cụ soi vùng chú ý, không phải lời giải thích chính xác; mức tin được của nó được đo
bằng phép thử che vùng ở ``scripts/06_evaluate.py``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class ServingModel(nn.Module):
    """Bọc một mô hình timm (ConvNeXt hoặc ViT) thành đồ thị ``ảnh -> (logits, class_map)``."""

    def __init__(self, model: nn.Module, mean, std) -> None:
        super().__init__()
        self.model = model.eval()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.is_vit = hasattr(model, "patch_embed") and hasattr(model, "blocks")
        if not self.is_vit and not (hasattr(model, "head") and hasattr(model.head, "fc")):
            raise NotImplementedError("Chỉ hỗ trợ xuất ConvNeXt và ViT của timm.")

    def forward(self, image: torch.Tensor):
        x = (image - self.mean) / self.std
        features = self.model.forward_features(x)
        logits = self.model.forward_head(features)
        if self.is_vit:
            tokens = features[:, self.model.num_prefix_tokens :]                 # [B, N, C]
            side = int(tokens.shape[1] ** 0.5)
            scores = self.model.head(self.model.fc_norm(tokens))                 # [B, N, K]
            class_map = scores.transpose(1, 2).reshape(scores.shape[0], -1, side, side)
        else:
            head = self.model.head
            weight = head.fc.weight[:, :, None, None]
            class_map = F.conv2d(head.norm(features), weight, head.fc.bias)      # [B, K, h, w]
        return logits, class_map


def store_weights_as_half(path: Path, min_elements: int = 1024) -> tuple[int, int]:
    """Lưu các tensor trọng số lớn ở dạng float16, kèm nút ``Cast`` đưa về float32 khi nạp.

    Tệp nhỏ đi khoảng một nửa (ConvNeXt-Tiny: khoảng 110 MB còn khoảng 56 MB, dưới giới hạn 100 MB mỗi tệp của
    GitHub) trong khi mọi phép tính lúc chạy vẫn là float32: onnxruntime gộp các nút ``Cast`` này thành hằng số
    ngay lúc mở mô hình. Sai khác duy nhất là trọng số bị làm tròn về độ chính xác nửa; mức ảnh hưởng được đo ở
    bước đánh giá (so tệp ONNX với mô hình PyTorch trên ảnh kiểm thử). Trả về (cỡ tệp trước, cỡ tệp sau).
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    before = path.stat().st_size
    model = onnx.load(str(path))
    graph = model.graph
    casts = []
    for initializer in list(graph.initializer):
        if initializer.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(initializer)
        if values.size < min_elements:
            continue
        half = values.astype(np.float16)
        if not np.isfinite(half).all():                      # giá trị vượt tầm float16: giữ nguyên float32
            continue
        stored = numpy_helper.from_array(half, initializer.name + "_fp16")
        casts.append(helper.make_node("Cast", [stored.name], [initializer.name], to=TensorProto.FLOAT,
                                      name=initializer.name + "_to_fp32"))
        graph.initializer.remove(initializer)
        graph.initializer.append(stored)
    nodes = casts + list(graph.node)                          # nút Cast phải đứng trước nút dùng trọng số
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return before, path.stat().st_size


def export_onnx(model: nn.Module, mean, std, size: int, path: Path, half_storage: bool = True) -> Path:
    """Ghi tệp ONNX (trục batch động) và trả về đường dẫn."""
    wrapper = ServingModel(model.float().cpu(), mean, std).eval()
    dummy = torch.rand(1, 3, size, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (dummy,), str(path), input_names=["image"], output_names=["logits", "class_map"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "class_map": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
    if half_storage:
        store_weights_as_half(path)
    return path
