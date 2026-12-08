"""Chẩn đoán bệnh sầu riêng từ ảnh: 15 lớp, hai bộ dữ liệu mở, kèm áp lực bệnh theo thời tiết.

- ``deep``: chỉ mục dữ liệu, chia tập theo nhóm ảnh gần trùng, huấn luyện, đánh giá, xuất ONNX.
- ``features``: 674 đặc trưng ảnh thủ công, dùng cho mốc so sánh học máy cổ điển.
- ``env``: thời tiết vùng trồng và hệ luật áp lực bệnh.
- ``serve``: quy trình ra quyết định và API của ứng dụng web.
"""

__version__ = "2.0.0"
