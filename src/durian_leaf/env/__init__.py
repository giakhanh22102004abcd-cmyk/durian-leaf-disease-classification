"""Yếu tố môi trường: thời tiết của vùng trồng và áp lực bệnh suy ra từ thời tiết.

Lớp này **không** phải mô hình học máy và **không** thay đổi xác suất do mô hình ảnh đưa ra. Nó là một bộ
quy tắc minh bạch dựng từ mô tả định tính trong tài liệu khuyến nông (ấm - ẩm - mưa kéo dài thuận lợi cho nấm
và tảo; nóng - khô thuận lợi cho côn trùng chích hút), dùng để xếp mức ưu tiên xử lý. Chưa có bộ dữ liệu công
khai nào ghép ảnh bệnh sầu riêng với số liệu thời tiết tại vườn, nên các ngưỡng ở đây chưa được kiểm chứng
bằng số liệu dịch bệnh thực tế - xem ``docs/02_yeu_to_moi_truong.md``.
"""

from .risk import PROFILES, DiseasePressure, WeatherSummary, advise, pressure_for_all, summarize
from .weather import REGIONS, Region, WeatherError, fetch_daily

__all__ = [
    "PROFILES",
    "REGIONS",
    "DiseasePressure",
    "Region",
    "WeatherError",
    "WeatherSummary",
    "advise",
    "fetch_daily",
    "pressure_for_all",
    "summarize",
]
