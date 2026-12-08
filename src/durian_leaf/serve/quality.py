"""Kiểm tra ảnh đầu vào trước khi tin kết quả chẩn đoán.

Ba phép đo, tính trên ảnh đã thu về đúng kích thước mô hình nhìn thấy:

- độ nét: phương sai của ảnh qua bộ lọc Laplace (ảnh nhòe cho giá trị thấp);
- độ sáng: trung bình mức xám 0 - 255;
- độ phân giải: cạnh ngắn của ảnh gốc.

Ngưỡng độ nét và độ sáng không đặt bằng cảm tính: chúng là phân vị của chính các ảnh phát triển (độ nét: phân
vị 1%; độ sáng: phân vị 0,5% và 99,5%), lưu trong thẻ mô hình. Ảnh nằm ngoài khoảng đó nghĩa là "mờ hơn / tối hơn /
sáng hơn gần như mọi ảnh mô hình từng thấy" và kết quả được gắn cảnh báo; ảnh không bị từ chối.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_LIMITS = {"min_side": 224, "sharpness_min": 20.0, "brightness_min": 45.0, "brightness_max": 215.0}


def measure(square_rgb: np.ndarray) -> dict:
    """Độ nét và độ sáng của ảnh vuông ``[S, S, 3]`` uint8."""
    gray = cv2.cvtColor(square_rgb, cv2.COLOR_RGB2GRAY)
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
    }


def assess(square_rgb: np.ndarray, width: int, height: int, limits: dict | None = None) -> dict:
    """Trả về ``{"ok": bool, "checks": [...]}``; mỗi phép kiểm ghi rõ giá trị đo, ngưỡng và kết luận."""
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    measured = measure(square_rgb)
    short_side = min(width, height)
    too_dark = measured["brightness"] < limits["brightness_min"]
    too_bright = measured["brightness"] > limits["brightness_max"]
    blurry = measured["sharpness"] < limits["sharpness_min"]
    small = short_side < limits["min_side"]
    # ``value`` và ``hint`` là lời cho người dùng; số đo thật nằm ở ``sharpness`` / ``brightness`` của kết quả.
    checks = [
        {
            "key": "resolution",
            "label": "Kích thước ảnh",
            "value": "ảnh quá nhỏ" if small else "đủ lớn",
            "rule": f"cạnh ngắn của ảnh từ {limits['min_side']} điểm ảnh trở lên",
            "ok": not small,
            "hint": "Ảnh quá nhỏ nên không thấy rõ vết bệnh. Hãy chụp bằng máy ảnh chính của điện thoại và gửi ảnh gốc.",
        },
        {
            "key": "sharpness",
            "label": "Độ nét",
            "value": "ảnh bị mờ" if blurry else "rõ nét",
            "rule": "ảnh phải rõ nét, thấy được vết bệnh",
            "ok": not blurry,
            "hint": "Ảnh bị mờ. Giữ chắc tay, chạm vào lá trên màn hình để lấy nét rồi chụp lại.",
        },
        {
            "key": "brightness",
            "label": "Ánh sáng",
            "value": "ảnh quá tối" if too_dark else "ảnh quá chói" if too_bright else "đủ sáng",
            "rule": "ảnh không quá tối, không quá chói",
            "ok": not (too_dark or too_bright),
            "hint": ("Ảnh quá tối. Hãy chụp lại ở chỗ đủ sáng." if too_dark
                     else "Ảnh quá chói. Hãy chụp lại, đừng chụp ngược nắng hoặc để nắng rọi thẳng vào lá."),
        },
    ]
    return {"ok": all(check["ok"] for check in checks), "checks": checks, **measured}
