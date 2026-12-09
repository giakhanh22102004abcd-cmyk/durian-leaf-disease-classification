"""Giai đoạn B - tinh chỉnh toàn bộ mạng (fine-tuning) trên bộ đệm ảnh, tăng cường dữ liệu trên GPU.

Thiết kế để chạy được trên GPU 4 GB và máy ít RAM:

- ảnh đọc từ tệp ánh xạ bộ nhớ theo từng lô, không nạp cả bộ dữ liệu vào RAM;
- tăng cường dữ liệu (cắt - co ngẫu nhiên, lật, xoay, đổi sáng / tương phản / bão hòa, làm mờ) thực hiện
  theo lô trên GPU bằng một phép lấy mẫu lại duy nhất;
- độ chính xác hỗn hợp (AMP), ``channels_last``, trung bình trượt trọng số (EMA);
- chế độ gọn bộ nhớ (``grad_checkpointing``): không giữ activation của mọi khối cho bước lan truyền ngược mà
  tính lại từng khối khi cần. Gradient không đổi, chỉ tốn thêm khoảng một lượt tính xuôi, đổi lại bộ nhớ GPU
  giảm mạnh - cần khi GPU 4 GB đang bị chương trình khác dùng chung, vì tràn bộ nhớ đồ họa sang RAM làm
  mọi thứ chậm đi nhiều lần.

Số epoch là **cố định**: không dừng sớm theo fold kiểm định, nên điểm kiểm định chéo không bị lạc quan do
chọn epoch.
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import embed


@dataclass
class TrainConfig:
    backbone: str = "convnext_tiny"
    train_size: int = 288
    eval_size: int = 320
    epochs: int = 20
    batch_size: int = 32
    lr: float = 2e-4
    weight_decay: float = 0.05
    warmup_epochs: float = 1.0
    label_smoothing: float = 0.1
    drop_path: float = 0.1
    mixup_alpha: float = 0.2      # 0 = tắt; áp dụng CutMix / MixUp xen kẽ cho một nửa số lô
    ema_decay: float = 0.998
    min_scale: float = 0.35       # diện tích nhỏ nhất của vùng cắt ngẫu nhiên
    seed: int = 42
    grad_checkpointing: bool = False   # gọn bộ nhớ GPU: tính lại activation từng khối khi lan truyền ngược
    field_aug: bool = False       # thêm các kiểu hỏng ảnh của điện thoại và ứng dụng nhắn tin (``field_augment``)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gpu_is_shared(min_free_gb: float = 3.0) -> bool:
    """True khi bộ nhớ GPU còn trống ít hơn ``min_free_gb`` - dấu hiệu có chương trình khác đang dùng GPU."""
    free, _ = torch.cuda.mem_get_info()
    return free < min_free_gb * 1024**3


# --- Tăng cường dữ liệu trên GPU ---------------------------------------------
def gpu_augment(x: torch.Tensor, size: int, min_scale: float, generator: torch.Generator) -> torch.Tensor:
    """``x``: ``[B, 3, S, S]`` trong [0, 1]. Trả về ``[B, 3, size, size]`` đã tăng cường.

    Hình học: cắt - co ngẫu nhiên (diện tích ``min_scale``..1, tỉ lệ 3/4..4/3), xoay bất kỳ, lật ngang / dọc -
    gộp trong một ma trận affine cho mỗi ảnh. Quang học: độ sáng, tương phản, bão hòa (±25%), 20% số ảnh
    bị làm mờ nhẹ - mô phỏng điều kiện chụp ngoài vườn (nắng gắt, bóng râm, rung tay).
    """
    b, device = x.shape[0], x.device

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    area = min_scale + (1.0 - min_scale) * rand(b)
    log_ratio = (rand(b) * 2 - 1) * math.log(4 / 3)
    ratio = torch.exp(log_ratio)
    sx = torch.sqrt(area * ratio).clamp(max=1.0)
    sy = torch.sqrt(area / ratio).clamp(max=1.0)
    tx = (rand(b) * 2 - 1) * (1 - sx)
    ty = (rand(b) * 2 - 1) * (1 - sy)
    angle = (rand(b) * 2 - 1) * math.pi * (rand(b) < 0.5)          # một nửa số ảnh được xoay tự do
    flip_x = torch.where(rand(b) < 0.5, -1.0, 1.0)
    flip_y = torch.where(rand(b) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = sx * cos * flip_x
    theta[:, 0, 1] = -sy * sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sx * sin * flip_x
    theta[:, 1, 1] = sy * cos * flip_y
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, (b, 3, size, size), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    brightness = 1 + (rand(b, 1, 1, 1) * 2 - 1) * 0.25
    contrast = 1 + (rand(b, 1, 1, 1) * 2 - 1) * 0.25
    saturation = 1 + (rand(b, 1, 1, 1) * 2 - 1) * 0.25
    out = out * brightness
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * contrast + mean
    gray = out.mean(dim=1, keepdim=True)
    out = (out - gray) * saturation + gray
    blur = rand(b) < 0.2
    if blur.any():
        kernel = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device)
        kernel = (kernel[:, None] * kernel[None, :] / 256.0).expand(3, 1, 5, 5)
        out[blur] = F.conv2d(out[blur], kernel, padding=2, groups=3)
    return out.clamp_(0, 1)


def field_augment(x: torch.Tensor, generator: torch.Generator, rng: np.random.Generator) -> torch.Tensor:
    """Các kiểu hỏng ảnh mà ``gpu_augment`` chưa có, gặp khi ảnh đi từ điện thoại của nhà vườn tới mô hình.

    Mỗi kiểu áp cho một phần lô, độc lập nhau: lệch cân bằng trắng (một nửa số ảnh, mỗi kênh ±12%), đổi gamma
    (30%, x0,67..1,5), phơi sáng sai (20%, x0,55..1,45), độ phân giải thấp (30%, thu về 25..75% cạnh rồi phóng
    lại), nhiễu hạt (25%, sigma 0,01..0,08) và cuối cùng nén JPEG như khi gửi qua Zalo hay Messenger (35%, chất
    lượng 10..74). Nén JPEG làm trên CPU bằng OpenCV, giống hệt phép thử độ bền ở bước đánh giá.
    """
    b, device, size = x.shape[0], x.device, x.shape[-1]

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    gains = 1 + (rand(b, 3, 1, 1) * 2 - 1) * 0.12
    x = torch.where(rand(b, 1, 1, 1) < 0.5, x * gains, x)
    gamma = torch.exp((rand(b, 1, 1, 1) * 2 - 1) * math.log(1.5))
    x = torch.where(rand(b, 1, 1, 1) < 0.3, x.clamp(1e-4, 1) ** gamma, x)
    exposure = 0.55 + 0.9 * rand(b, 1, 1, 1)
    x = torch.where(rand(b, 1, 1, 1) < 0.2, x * exposure, x).clamp(0, 1)
    sides = (size * (0.25 + 0.5 * rand(b))).long().tolist()
    for i in torch.nonzero(rand(b) < 0.3).flatten().tolist():
        small = F.interpolate(x[i : i + 1], size=(sides[i], sides[i]), mode="area")
        x[i : i + 1] = F.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)
    sigma = 0.01 + 0.07 * rand(b, 1, 1, 1)
    noise = torch.randn(x.shape, device=device, generator=generator) * sigma
    x = torch.where(rand(b, 1, 1, 1) < 0.25, x + noise, x).clamp(0, 1)
    chosen = np.flatnonzero(rng.random(b) < 0.35)
    if len(chosen):
        import cv2

        index = torch.from_numpy(chosen).to(device)
        arrays = (x[index] * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        decoded = []
        for array in arrays:
            quality = int(rng.integers(10, 75))
            ok, encoded = cv2.imencode(".jpg", np.ascontiguousarray(array[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
            decoded.append(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1])
        x[index] = torch.from_numpy(np.stack(decoded).copy()).to(device).permute(0, 3, 1, 2).float() / 255.0
    return x


def mix_batch(x: torch.Tensor, y: torch.Tensor, n_classes: int, alpha: float, smoothing: float, rng):
    """Nhãn mềm (làm trơn nhãn) và, với xác suất 1/2, MixUp hoặc CutMix."""
    target = torch.full((len(y), n_classes), smoothing / n_classes, device=x.device)
    target.scatter_(1, y[:, None], 1.0 - smoothing + smoothing / n_classes)
    if alpha <= 0 or rng.random() < 0.5:
        return x, target
    lam = float(rng.beta(alpha, alpha))
    perm = torch.randperm(len(y), device=x.device)
    if rng.random() < 0.5:                                   # MixUp
        x = lam * x + (1 - lam) * x[perm]
    else:                                                    # CutMix
        size = x.shape[-1]
        cut = int(size * math.sqrt(1 - lam))
        cy, cx = int(rng.integers(size)), int(rng.integers(size))
        y0, y1 = max(cy - cut // 2, 0), min(cy + cut // 2, size)
        x0, x1 = max(cx - cut // 2, 0), min(cx + cut // 2, size)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (size * size)
    return x, lam * target + (1 - lam) * target[perm]


# --- Mô hình ----------------------------------------------------------------
def build_model(config: TrainConfig, n_classes: int, pretrained: bool = True):
    import timm

    timm_name, _ = embed.BACKBONES[config.backbone]
    kwargs: dict = {"drop_path_rate": config.drop_path}
    if "vit_" in timm_name:
        kwargs.update(img_size=config.train_size, dynamic_img_size=True)
    model = timm.create_model(timm_name, pretrained=pretrained, num_classes=n_classes, **kwargs)
    cfg = model.pretrained_cfg
    return model, tuple(cfg["mean"]), tuple(cfg["std"])


def _normalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    mean_t = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


MEMORY_RETRIES = 12             # máy dùng chung: RAM có lúc cạn trong chốc lát, chờ rồi thử lại thay vì bỏ cả fold
MEMORY_WAIT_SECONDS = 10.0


def _batch_to_float(cache: np.ndarray, rows: np.ndarray, device: str) -> torch.Tensor:
    order = np.argsort(rows)                                   # đọc tệp ánh xạ theo thứ tự tăng dần
    for attempt in range(MEMORY_RETRIES + 1):
        try:
            batch = np.empty((len(rows), *cache.shape[1:]), dtype=np.uint8)
            batch[order] = cache[rows[order]]
            break
        except MemoryError:                                    # cùng lô, cùng thứ tự: kết quả huấn luyện không đổi
            if attempt == MEMORY_RETRIES:
                raise
            print(f"   (RAM cạn khi nạp lô ảnh, chờ {MEMORY_WAIT_SECONDS:.0f} giây rồi thử lại - lần {attempt + 1})",
                  flush=True)
            time.sleep(MEMORY_WAIT_SECONDS)
    return torch.from_numpy(batch).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


@torch.no_grad()
def predict_logits(
    model, cache: np.ndarray, rows: np.ndarray, mean, std, size: int, batch_size: int = 16,
    device: str = "cuda", tta: bool = True, transform=None,
) -> np.ndarray:
    """Logit của các ảnh ``rows``; ``tta=True`` lấy trung bình ảnh gốc và ảnh lật ngang.

    ``transform`` (tùy chọn) là hàm nhận ``[B, 3, S, S]`` trong [0, 1] và trả về ảnh đã biến đổi - dùng cho
    phép thử độ bền với điều kiện chụp.
    """
    model.eval()
    outputs = []
    for start in range(0, len(rows), batch_size):
        x = _batch_to_float(cache, rows[start : start + batch_size], device)
        if transform is not None:
            x = transform(x).clamp(0, 1)
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        x = _normalize(x, mean, std).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x)
            if tta:
                logits = (logits + model(torch.flip(x, dims=[3]))) / 2
        outputs.append(logits.float().cpu().numpy())
    return np.concatenate(outputs)


def train_one(
    config: TrainConfig, cache: np.ndarray, labels: np.ndarray, train_rows: np.ndarray,
    val_rows: np.ndarray | None, n_classes: int, device: str = "cuda", log=print,
):
    """Huấn luyện một mô hình. Trả về ``(model EMA, mean, std, lịch sử, logit kiểm định hoặc None)``."""
    seed_everything(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    model, mean, std = build_model(config, n_classes)
    model = model.to(device).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    if config.grad_checkpointing:
        if not hasattr(model, "set_grad_checkpointing"):
            raise NotImplementedError(f"{config.backbone} không hỗ trợ grad_checkpointing")
        model.set_grad_checkpointing(True)                    # chỉ mô hình đang học; EMA chỉ suy luận
        warnings.filterwarnings("ignore", message=".*use_reentrant.*")
    for parameter in ema.parameters():
        parameter.requires_grad_(False)

    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if parameter.ndim <= 1 or name.endswith(".bias") else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr,
    )
    steps_per_epoch = len(train_rows) // config.batch_size
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = int(steps_per_epoch * config.warmup_epochs)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return config.lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return config.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))

    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    y_all = torch.from_numpy(labels).to(device)
    history, step, val_logits = [], 0, None
    started = time.time()
    for epoch in range(config.epochs):
        model.train()
        order = rng.permutation(train_rows)
        running, seen = 0.0, 0
        for b in range(steps_per_epoch):
            rows = order[b * config.batch_size : (b + 1) * config.batch_size]
            x = _batch_to_float(cache, rows, device)
            x = gpu_augment(x, config.train_size, config.min_scale, generator)
            if config.field_aug:
                x = field_augment(x, generator, rng)
            x, target = mix_batch(
                x, y_all[torch.from_numpy(rows).to(device)], n_classes, config.mixup_alpha,
                config.label_smoothing, rng,
            )
            x = _normalize(x, mean, std).contiguous(memory_format=torch.channels_last)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = torch.sum(-target * F.log_softmax(model(x).float(), dim=1), dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            # EMA có khởi động: hệ số nhỏ ở các bước đầu để EMA không kẹt ở trọng số tiền huấn luyện.
            ema_decay = min(config.ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p.detach(), alpha=1 - ema_decay)
                for b_ema, b_model in zip(ema.buffers(), model.buffers()):
                    b_ema.copy_(b_model)
            running += loss.item() * len(rows)
            seen += len(rows)
        record = {"epoch": epoch + 1, "train_loss": running / seen, "seconds": time.time() - started}
        last = epoch + 1 == config.epochs
        if val_rows is not None and (last or (epoch + 1) % 5 == 0):
            val_logits = predict_logits(ema, cache, val_rows, mean, std, config.eval_size, device=device, tta=last)
            y_val = labels[val_rows]
            record["val_f1_macro"] = float(f1_score(y_val, val_logits.argmax(1), average="macro"))
            record["val_accuracy"] = float((val_logits.argmax(1) == y_val).mean())
            if device == "cuda":
                torch.cuda.empty_cache()                      # trả lại bộ nhớ đệm của bước kiểm định
        history.append(record)
        log(
            f"   [{config.backbone} seed {config.seed}] epoch {epoch + 1:>2}/{config.epochs} "
            f"loss {record['train_loss']:.4f}"
            + (f"  val F1 {record['val_f1_macro']:.4f} acc {record['val_accuracy']:.4f}" if "val_f1_macro" in record else "")
            + f"  ({record['seconds']:.0f}s)"
        )
    return ema, mean, std, history, val_logits


def config_dict(config: TrainConfig) -> dict:
    return asdict(config)
