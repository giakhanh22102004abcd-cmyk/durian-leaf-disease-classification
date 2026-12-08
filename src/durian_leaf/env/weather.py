"""Lấy thời tiết theo ngày của một vùng trồng từ Open-Meteo (miễn phí, không cần khóa API).

Mỗi lần gọi trả về 7 ngày đã qua và 7 ngày dự báo: nhiệt độ trung bình / cao nhất / thấp nhất, lượng mưa, độ
ẩm trung bình và số giờ "lá ướt" ước lượng (giờ có độ ẩm từ 90% trở lên hoặc có mưa). Chỉ tọa độ của vùng
trồng được gửi đi; không có dữ liệu nào của người dùng.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

API_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 12
CACHE_SECONDS = 30 * 60
WET_HUMIDITY = 90.0        # % - ngưỡng độ ẩm coi như bề mặt lá còn ướt


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    latitude: float
    longitude: float
    note: str = ""


# Một số vùng trồng sầu riêng lớn. Tọa độ là trung tâm huyện / thành phố, đủ cho thời tiết cấp vùng.
REGIONS: tuple[Region, ...] = (
    Region("krong_pac", "Krông Pắc - Đắk Lắk", 12.69, 108.30, "Tây Nguyên"),
    Region("bao_loc", "Bảo Lộc - Lâm Đồng", 11.55, 107.81, "Tây Nguyên"),
    Region("gia_nghia", "Gia Nghĩa - Đắk Nông", 12.00, 107.69, "Tây Nguyên"),
    Region("chu_puh", "Chư Pưh - Gia Lai", 13.50, 108.10, "Tây Nguyên"),
    Region("dong_xoai", "Đồng Xoài - Bình Phước", 11.53, 106.88, "Đông Nam Bộ"),
    Region("long_khanh", "Long Khánh - Đồng Nai", 10.93, 107.24, "Đông Nam Bộ"),
    Region("cai_lay", "Cai Lậy - Tiền Giang", 10.41, 106.12, "Tây Nam Bộ"),
    Region("cho_lach", "Chợ Lách - Bến Tre", 10.26, 106.12, "Tây Nam Bộ"),
    Region("vinh_long", "Vĩnh Long", 10.25, 105.97, "Tây Nam Bộ"),
    Region("khanh_son", "Khánh Sơn - Khánh Hòa", 12.02, 108.94, "Nam Trung Bộ"),
)
REGION_BY_KEY: dict[str, Region] = {r.key: r for r in REGIONS}


class WeatherError(RuntimeError):
    """Không lấy được thời tiết (mất mạng, dịch vụ lỗi, dữ liệu thiếu)."""


_cache: dict[tuple[float, float], tuple[float, list[dict]]] = {}


def _parse(payload: dict) -> list[dict]:
    daily, hourly = payload.get("daily") or {}, payload.get("hourly") or {}
    dates = daily.get("time") or []
    if not dates:
        raise WeatherError("Dịch vụ thời tiết không trả về dữ liệu theo ngày.")
    wet_hours: dict[str, int] = {date: 0 for date in dates}
    for stamp, humidity, rain in zip(
        hourly.get("time") or [], hourly.get("relative_humidity_2m") or [], hourly.get("precipitation") or []
    ):
        date = stamp[:10]
        if date in wet_hours and ((humidity or 0) >= WET_HUMIDITY or (rain or 0) > 0):
            wet_hours[date] += 1
    today = (payload.get("current") or {}).get("time", "")[:10] or None
    days = []
    for i, date in enumerate(dates):
        def value(name: str, index: int = i):
            series = daily.get(name) or []
            return series[index] if index < len(series) else None

        days.append(
            {
                "date": date,
                "is_forecast": bool(today) and date > today,
                "temp_mean": value("temperature_2m_mean"),
                "temp_max": value("temperature_2m_max"),
                "temp_min": value("temperature_2m_min"),
                "rain_mm": value("precipitation_sum"),
                "humidity_mean": value("relative_humidity_2m_mean"),
                "wet_hours": wet_hours[date],
            }
        )
    return days


def fetch_daily(latitude: float, longitude: float, past_days: int = 7, forecast_days: int = 7) -> list[dict]:
    """Danh sách ngày (cũ -> mới) kèm số đo; ném :class:`WeatherError` nếu không lấy được."""
    key = (round(latitude, 2), round(longitude, 2))
    cached = _cache.get(key)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]
    query = urllib.parse.urlencode(
        {
            "latitude": key[0],
            "longitude": key[1],
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                     "relative_humidity_2m_mean",
            "hourly": "relative_humidity_2m,precipitation",
            "current": "temperature_2m",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "Asia/Ho_Chi_Minh",
        }
    )
    request = urllib.request.Request(f"{API_URL}?{query}", headers={"User-Agent": "durian-leaf-demo"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
        raise WeatherError(f"Không lấy được thời tiết: {error}") from error
    days = _parse(payload)
    _cache[key] = (time.time(), days)
    return days
