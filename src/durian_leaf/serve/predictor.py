"""Chạy mô hình ONNX: ảnh -> xác suất đã hiệu chỉnh của các lớp và bản đồ vùng chú ý.

Tiền xử lý phải trùng tuyệt đối với lúc huấn luyện (``deep.data.to_square``): giải mã có tôn trọng hướng EXIF,
ép ảnh về hình vuông cạnh ``input_size`` bằng nội suy vùng (không cắt), rồi chia 255. Chuẩn hóa nằm trong đồ thị.

Mô hình chỉ biết 16 tình trạng của cây sầu riêng, nên đưa ảnh con chó vào nó vẫn chọn một bệnh, và thường tỏ ra rất
chắc. Vì thế ứng dụng nối thêm một đầu nhỏ, ``durian_v3.scope.onnx``, trả lời câu hỏi trước đó: trong ảnh có cây
không. Đầu này dùng lại đặc trưng của chính mô hình nên không tốn thêm thời gian (``deep.scope``, bước 9).
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAX_DECODE_SIDE = 2400      # ảnh lớn hơn được thu nhỏ ngay khi giải mã để tiết kiệm bộ nhớ
OVERLAY_SIDE = 720          # cạnh dài của ảnh phủ vùng chú ý trả về cho giao diện


class ImageError(ValueError):
    """Tệp tải lên không đọc được thành ảnh."""


def decode_image(data: bytes) -> np.ndarray:
    """Byte của tệp ảnh -> mảng RGB uint8. Ném ``ImageError`` nếu không phải ảnh hợp lệ."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ImageError("Không đọc được tệp này thành ảnh (hỗ trợ JPG, PNG, WebP, BMP).")
    height, width = image.shape[:2]
    scale = MAX_DECODE_SIDE / max(height, width)
    if scale < 1.0:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_square(image: np.ndarray, size: int) -> np.ndarray:
    """Ép về ``size x size`` giống hệt ``deep.data.to_square``."""
    height, width = image.shape[:2]
    if height == size and width == size:
        return image
    interpolation = cv2.INTER_AREA if max(height, width) > size else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


@dataclass
class Prediction:
    probabilities: np.ndarray       # [K], đã chia nhiệt độ
    class_map: np.ndarray           # [K, h, w], trung bình ảnh gốc và ảnh lật
    square: np.ndarray              # ảnh vuông mô hình đã nhìn, uint8 RGB
    in_scope: bool = True           # False: ảnh không giống ảnh chụp cây, tên bệnh lúc này vô nghĩa

    @property
    def top(self) -> int:
        return int(self.probabilities.argmax())

    def attention(self, class_index: int | None = None) -> np.ndarray:
        """Bản đồ ``[h, w]`` trong [0, 1] của một lớp: phần điểm dương, chia cho giá trị lớn nhất."""
        index = self.top if class_index is None else class_index
        positive = np.maximum(self.class_map[index], 0.0)
        peak = float(positive.max())
        return positive / peak if peak > 1e-6 else np.zeros_like(positive)


class Predictor:
    """Giữ một phiên onnxruntime và thẻ mô hình (``models/durian_v3.json``)."""

    def __init__(self, model_path: Path, card_path: Path) -> None:
        import onnxruntime as ort

        self.card = json.loads(card_path.read_text(encoding="utf-8"))
        self.classes: list[str] = self.card["classes"]
        self.size: int = int(self.card["input_size"])
        self.temperature: float = float(self.card.get("temperature", 1.0))
        self.threshold: float = float(self.card.get("accept_threshold", 0.7))
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(self.card.get("threads", 4))
        scope = self.card.get("scope") or {}
        patch = model_path.with_name(scope["file"]) if scope.get("file") else None
        self.scope_threshold: float | None = float(scope["threshold"]) if patch is not None and patch.exists() else None
        # Tệp ONNX là một thông điệp protobuf: nối thêm một thông điệp cùng loại là thêm nút vào đồ thị. Nhờ vậy đầu
        # nhận ra ảnh lạ nằm trong một tệp vài KB, còn tệp trọng số 56 MB giữ nguyên từng byte.
        model = str(model_path) if self.scope_threshold is None else model_path.read_bytes() + patch.read_bytes()
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def predict(self, image_rgb: np.ndarray) -> Prediction:
        square = to_square(image_rgb, self.size)
        x = np.ascontiguousarray(square.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        batch = np.concatenate([x, x[:, :, :, ::-1]])                    # ảnh gốc + ảnh lật ngang
        outputs = ["logits", "class_map"] + ([] if self.scope_threshold is None else ["scope"])
        logits, class_map, *scope = self.session.run(outputs, {"image": batch})
        mean_logits = logits.mean(axis=0)
        mean_map = (class_map[0] + class_map[1][:, :, ::-1]) / 2.0
        in_scope = not scope or float(scope[0].mean()) >= self.scope_threshold
        return Prediction(softmax(mean_logits / self.temperature), mean_map, square, in_scope)


def render_overlay(image_rgb: np.ndarray, attention: np.ndarray, max_side: int = OVERLAY_SIDE) -> np.ndarray:
    """Phủ bản đồ vùng chú ý lên ảnh gốc (giữ tỷ lệ khung của ảnh gốc). Trả về RGB uint8."""
    height, width = image_rgb.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    out_w, out_h = max(1, round(width * scale)), max(1, round(height * scale))
    base = cv2.resize(image_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    heat = cv2.resize(attention.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_CUBIC).clip(0.0, 1.0)
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    alpha = (0.72 * heat**0.8)[..., None]                               # vùng không được chú ý giữ nguyên ảnh
    gray = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    muted = (0.55 * base + 0.45 * gray) * 0.9                           # làm dịu nền để vùng nóng nổi lên
    return (muted * (1.0 - alpha) + colour * alpha).clip(0, 255).astype(np.uint8)


def to_data_url(image_rgb: np.ndarray, quality: int = 86) -> str:
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Không mã hóa được ảnh JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
