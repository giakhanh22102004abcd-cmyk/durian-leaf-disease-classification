"""Phiên bản 2 - học sâu và học máy trên đặc trưng học sâu, 15 lớp, hai nguồn dữ liệu.

Các mô-đun ở đây chỉ phụ thuộc numpy / pandas / scikit-learn / OpenCV, riêng ``embed`` và ``finetune``
cần thêm PyTorch và timm (xem ``requirements-train.txt``). Ứng dụng web không cần PyTorch: mô hình được
xuất sang ONNX và chạy bằng onnxruntime.
"""
