"""Giai đoạn A - đặc trưng học sâu từ mạng tiền huấn luyện đóng băng ("học máy trên đặc trưng học sâu").

Mỗi ảnh đi qua một mạng đã huấn luyện sẵn (không cập nhật trọng số) để lấy một vector đặc trưng; bộ phân
loại phía sau là hồi quy logistic. Bước này rẻ (mỗi mạng chỉ chạy qua dữ liệu một lần) nên dùng để sàng lọc
kiến trúc trước khi tinh chỉnh toàn bộ mạng ở giai đoạn B.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data

# Tên hiển thị -> (tên mô hình timm, cạnh ảnh đầu vào)
BACKBONES: dict[str, tuple[str, int]] = {
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", 224),
    "dinov2_vitb14": ("vit_base_patch14_dinov2.lvd142m", 224),
    "convnext_tiny": ("convnext_tiny.in12k_ft_in1k", 256),
    "convnextv2_tiny": ("convnextv2_tiny.fcmae_ft_in22k_in1k", 256),
    "efficientnetv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", 256),
    "mobilenetv4_m": ("mobilenetv4_conv_medium.e500_r256_in1k", 256),
}


def embedding_path(name: str) -> Path:
    return data.DEEP_DIR / f"emb_{name}.npy"


def create_backbone(name: str, num_classes: int = 0, pretrained: bool = True):
    """Tạo mạng timm và trả về ``(model, mean, std, size)`` đúng với cấu hình tiền huấn luyện của nó."""
    import timm

    timm_name, size = BACKBONES[name]
    kwargs = {"img_size": size} if "vit_" in timm_name else {}
    model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, **kwargs)
    cfg = model.pretrained_cfg
    return model, tuple(cfg["mean"]), tuple(cfg["std"]), size


def to_input(batch_uint8: torch.Tensor, mean, std, size: int) -> torch.Tensor:
    """``[B, S, S, 3]`` uint8 trên GPU -> ``[B, 3, size, size]`` đã chuẩn hóa."""
    x = batch_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    mean_t = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


@torch.no_grad()
def extract(name: str, cache: np.ndarray, batch_size: int = 64, device: str = "cuda") -> np.ndarray:
    """Vector đặc trưng (trung bình của ảnh gốc và ảnh lật ngang) cho mọi ảnh trong bộ đệm."""
    model, mean, std, size = create_backbone(name)
    model = model.to(device).eval()
    outputs = []
    for start in range(0, len(cache), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(cache[start : start + batch_size])).to(device)
        x = to_input(batch, mean, std, size)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            features = model(x) + model(torch.flip(x, dims=[3]))
        outputs.append((features.float() / 2).cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(outputs).astype(np.float32)


def load_or_extract(name: str, cache: np.ndarray, refresh: bool = False, batch_size: int = 64) -> np.ndarray:
    path = embedding_path(name)
    if path.exists() and not refresh:
        saved = np.load(path)
        if len(saved) == len(cache):
            return saved
    embeddings = extract(name, cache, batch_size=batch_size)
    np.save(path, embeddings)
    return embeddings
