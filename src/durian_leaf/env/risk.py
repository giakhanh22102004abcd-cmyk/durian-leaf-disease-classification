"""Áp lực bệnh theo thời tiết và khuyến nghị mức ưu tiên xử lý.

Cách tính, theo thứ tự:

1. Tóm tắt một cửa sổ thời tiết (mặc định 7 ngày) thành vài con số: nhiệt độ, độ ẩm, số ngày mưa, tổng mưa,
   số giờ lá ướt mỗi ngày.
2. Quy các con số đó về ba chỉ số trong [0, 1]: ``wetness`` (ẩm ướt trên tán), ``dryness`` (khô hanh),
   ``waterlogging`` (đất úng).
3. Mỗi bệnh có một hồ sơ: khoảng nhiệt độ thuận lợi và kiểu thời tiết nó ưa. Áp lực = mức hợp nhiệt độ x chỉ số
   thời tiết tương ứng, thang 0 - 100.
4. Mức ưu tiên xử lý ghép ba thứ: bệnh gì (mức nghiêm trọng), mô hình chắc đến đâu, thời tiết có đang đẩy
   bệnh lên không.

Các ngưỡng là **quy ước vận hành của dự án**, đặt theo mô tả định tính của tài liệu khuyến nông (cột
``basis``); chúng chưa được hiệu chỉnh bằng số liệu dịch bệnh tại vườn.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..deep.taxonomy import CLASS_INFO

RAIN_DAY_MM = 1.0
LEVELS = ((65.0, "cao"), (35.0, "trung bình"), (0.0, "thấp"))


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def _trapezoid(x: float, low: float, opt_low: float, opt_high: float, high: float) -> float:
    """1 trong khoảng tối ưu, giảm tuyến tính về 0 ở hai đầu."""
    if x <= low or x >= high:
        return 0.0
    if x < opt_low:
        return (x - low) / (opt_low - low)
    if x > opt_high:
        return (high - x) / (high - opt_high)
    return 1.0


@dataclass(frozen=True)
class WeatherSummary:
    days: int
    temp_mean: float
    temp_max: float
    humidity_mean: float
    rain_days: int
    rain_total: float
    wet_hours: float           # số giờ lá ướt trung bình mỗi ngày

    @property
    def wetness(self) -> float:
        humid = _clip((self.humidity_mean - 70.0) / 25.0)               # 70% -> 0, 95% -> 1
        rainy = _clip(self.rain_days / (self.days * 5.0 / 7.0))          # 5 ngày mưa / tuần -> 1
        leaf_wet = _clip(self.wet_hours / 12.0)                          # 12 giờ ướt / ngày -> 1
        return (humid + rainy + leaf_wet) / 3.0

    @property
    def dryness(self) -> float:
        dry_air = _clip((80.0 - self.humidity_mean) / 25.0)              # 80% -> 0, 55% -> 1
        no_rain = 1.0 - _clip(self.rain_days / (self.days * 4.0 / 7.0))
        return (dry_air + no_rain) / 2.0

    @property
    def waterlogging(self) -> float:
        return _clip(self.rain_total / (150.0 * self.days / 7.0))        # 150 mm / tuần -> 1

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "wetness": round(self.wetness, 3),
            "dryness": round(self.dryness, 3),
            "waterlogging": round(self.waterlogging, 3),
        }


def summarize(days: list[dict]) -> WeatherSummary:
    """Tóm tắt danh sách ngày (đầu ra của ``weather.fetch_daily`` hoặc số liệu nhập tay)."""
    valid = [d for d in days if d.get("temp_mean") is not None]
    if not valid:
        raise ValueError("Không có ngày nào có số liệu nhiệt độ.")

    def mean(name: str, default: float) -> float:
        values = [d[name] for d in valid if d.get(name) is not None]
        return sum(values) / len(values) if values else default

    rains = [d.get("rain_mm") or 0.0 for d in valid]
    return WeatherSummary(
        days=len(valid),
        temp_mean=round(mean("temp_mean", 27.0), 1),
        temp_max=round(max(d.get("temp_max") or d["temp_mean"] for d in valid), 1),
        humidity_mean=round(mean("humidity_mean", 80.0), 1),
        rain_days=sum(r >= RAIN_DAY_MM for r in rains),
        rain_total=round(sum(rains), 1),
        wet_hours=round(mean("wet_hours", 0.0), 1),
    )


# Quy ước đổi điều người trồng tự thấy ở vườn ("mấy ngày qua không mưa / mưa ít / mưa nhiều") thành số liệu một
# tuần, để bước tính mức gấp dùng được ngay cả khi không có số liệu khí tượng. Đây là quy ước của dự án.
OBSERVED_RAIN: dict[str, dict] = {
    "much": {"rain_days": 5, "rain_total": 100.0, "humidity_mean": 90.0, "wet_hours": 12.0,
             "temp_mean": 27.0, "temp_max": 31.0},
    "little": {"rain_days": 2, "rain_total": 15.0, "humidity_mean": 80.0, "wet_hours": 6.0,
               "temp_mean": 28.0, "temp_max": 32.0},
    "none": {"rain_days": 0, "rain_total": 0.0, "humidity_mean": 68.0, "wet_hours": 2.0,
             "temp_mean": 29.0, "temp_max": 33.0},
}


def observed_summary(
    rain: str, harsh_sun: bool = False, soggy_soil: bool = False, base: WeatherSummary | None = None
) -> WeatherSummary:
    """Tóm tắt thời tiết 7 ngày dựng từ quan sát của người trồng.

    ``rain``: ``"none"`` | ``"little"`` | ``"much"``. Nhiệt độ lấy từ thời tiết vùng (``base``) nếu có. Nắng gắt
    đẩy nhiệt độ cao nhất lên ít nhất 36 °C và hạ độ ẩm 8 điểm; đất sũng nước được coi như tuần có ít nhất 120 mm mưa.
    """
    fields = dict(OBSERVED_RAIN[rain])
    if base is not None:
        fields["temp_mean"], fields["temp_max"] = base.temp_mean, base.temp_max
    if harsh_sun:
        fields["temp_max"] = max(fields["temp_max"], 36.0)
        fields["humidity_mean"] -= 8.0
    if soggy_soil:
        fields["rain_total"] = max(fields["rain_total"], 120.0)
    return WeatherSummary(days=7, **fields)


@dataclass(frozen=True)
class Profile:
    kind: str                                   # "wet" | "wet_soil" | "dry" | "stress" | "soil" | "none"
    temp: tuple[float, float, float, float]     # thấp, tối ưu dưới, tối ưu trên, cao (°C)
    basis: str                                  # căn cứ định tính


WARM_WET = (18.0, 24.0, 31.0, 36.0)
PROFILES: dict[str, Profile] = {
    "healthy": Profile("none", WARM_WET, "-"),
    "algal_spot": Profile(
        "wet", WARM_WET,
        "Tảo Cephaleuros ưa ấm, ẩm, mưa thường xuyên; lá ướt lâu và tán kém thông thoáng làm bệnh nặng hơn "
        "(Mississippi State Extension; UH CTAHR PD-43; Clemson HGIC).",
    ),
    "leaf_blight": Profile(
        "stress", WARM_WET,
        "Cháy lá không rõ tác nhân thường gắn với nắng nóng - khô hanh hoặc rễ bị úng; chỉ số lấy mức cao hơn "
        "trong hai kiểu căng thẳng đó (quy ước của dự án).",
    ),
    "anthracnose": Profile(
        "wet", (18.0, 24.0, 31.0, 35.0),
        "Bào tử Colletotrichum phát tán nhờ nước mưa bắn trong tán; bệnh tăng trong các đợt mưa ẩm kéo dài "
        "(nghiên cứu thán thư xoài ở Philippines; Colletotrichum trên sầu riêng ở Hải Nam).",
    ),
    "phomopsis_spot": Profile(
        "wet", WARM_WET,
        "Nấm Phomopsis phát triển khi trời ấm và độ ẩm rất cao, nhất là mùa mưa; lây nhờ nước mưa bắn từ lá "
        "già lên đọt non (Plantix).",
    ),
    "rhizoctonia_blight": Profile(
        "wet", (20.0, 25.0, 32.0, 36.0),
        "Rhizoctonia solani gây cháy lá vào mùa mưa, khi ấm và ẩm rất cao, lây qua lá chạm nhau trong tán rậm "
        "(Plantix; Plant Disease 92(4):648, 2008).",
    ),
    "thrips": Profile(
        "dry", (22.0, 27.0, 34.0, 40.0),
        "Bọ trĩ tăng mật số trong giai đoạn nóng, khô; mưa lớn rửa trôi bớt (kinh nghiệm IPM chung, chưa có "
        "nguồn riêng cho sầu riêng).",
    ),
    "stem_blight": Profile(
        "wet", WARM_WET,
        "Tác nhân của lớp này chưa được xác định; đốm lá và khô cành nói chung lây lan khi ẩm ướt kéo dài "
        "(quy ước của dự án).",
    ),
    "canker": Profile(
        "wet", WARM_WET,
        "Tác nhân của lớp này chưa được xác định; bệnh đốm, loét trên lá nói chung lây nhờ mưa bắn và lá ướt lâu "
        "(quy ước của dự án).",
    ),
    "pink_disease": Profile(
        "wet", WARM_WET, "Nấm hồng phát tán bào tử lên cành trong thời tiết ẩm ướt (Queensland DAF).",
    ),
    "gummosis": Profile(
        "wet_soil", (18.0, 22.0, 30.0, 34.0),
        "Nứt thân chảy nhựa thường do Phytophthora: mưa nhiều, đất úng, tán rậm; 20 - 30 °C thuận lợi cho bệnh "
        "(Queensland DAF; Lucid Phytophthora Key).",
    ),
    "mealybug": Profile(
        "dry", (22.0, 27.0, 34.0, 40.0),
        "Rệp sáp phát triển mạnh khi khô nóng, ít mưa (kinh nghiệm IPM chung, chưa có nguồn riêng cho sầu riêng).",
    ),
    "fruit_rot": Profile(
        "wet_soil", (18.0, 22.0, 30.0, 34.0),
        "Thối trái do Phytophthora: mưa nhiều; trái không có vết thương vẫn nhiễm khi độ ẩm từ 98% kéo dài "
        "72 giờ trở lên (Queensland DAF).",
    ),
    "sooty_mold": Profile(
        "dry", (22.0, 27.0, 34.0, 40.0),
        "Bồ hóng mọc trên mật của côn trùng chích hút, nên đi theo áp lực rệp sáp (quy ước của dự án).",
    ),
    "psyllid": Profile(
        "dry", (22.0, 27.0, 34.0, 40.0),
        "Rầy nhảy bùng phát theo các đợt cây ra đọt non (Cục BVTV; tài liệu Thái Lan, Philippines). Nguồn chưa nói rõ "
        "kiểu thời tiết; đặt như các côn trùng chích hút khác, tăng khi khô nóng (quy ước của dự án).",
    ),
    "yellow_leaf": Profile(
        "soil", WARM_WET,
        "Vàng lá thường đi cùng rễ bị thối do đất úng nước sau mưa lớn kéo dài (Queensland DAF; quy ước của dự án).",
    ),
}


@dataclass(frozen=True)
class DiseasePressure:
    key: str
    name_vi: str
    score: float            # 0 - 100
    level: str              # thấp | trung bình | cao
    driver: str             # yếu tố thời tiết quyết định
    basis: str

    def as_dict(self) -> dict:
        return asdict(self)


def _level(score: float) -> str:
    return next(label for threshold, label in LEVELS if score >= threshold)


def pressure(key: str, weather: WeatherSummary) -> DiseasePressure:
    """Áp lực của một bệnh trong điều kiện thời tiết đã tóm tắt."""
    profile = PROFILES[key]
    suitability = _trapezoid(weather.temp_mean, *profile.temp)
    if profile.kind == "wet":
        factor, driver = weather.wetness, "ẩm ướt trên tán"
    elif profile.kind == "wet_soil":
        factor, driver = 0.6 * weather.wetness + 0.4 * weather.waterlogging, "mưa nhiều, đất úng"
    elif profile.kind == "dry":
        factor, driver = weather.dryness, "khô, nóng, ít mưa"
    elif profile.kind == "stress":
        heat = _clip((weather.temp_max - 33.0) / 5.0) * weather.dryness
        suitability = 1.0
        if heat >= weather.waterlogging:
            factor, driver = heat, "nắng nóng, khô hanh"
        else:
            factor, driver = weather.waterlogging, "đất úng sau mưa lớn"
    elif profile.kind == "soil":
        suitability, factor, driver = 1.0, weather.waterlogging, "đất úng sau mưa lớn"
    else:
        suitability, factor, driver = 0.0, 0.0, "-"
    score = round(100.0 * suitability * factor, 1)
    return DiseasePressure(key, CLASS_INFO[key].name_vi, score, _level(score), driver, profile.basis)


def pressure_for_all(weather: WeatherSummary) -> list[DiseasePressure]:
    """Áp lực của mọi bệnh, xếp giảm dần."""
    items = [pressure(key, weather) for key in PROFILES if key != "healthy"]
    return sorted(items, key=lambda item: item.score, reverse=True)


PRIORITIES = {
    1: ("Ưu tiên 1", "Xử lý trong 24 - 48 giờ"),
    2: ("Ưu tiên 2", "Xử lý trong tuần này"),
    3: ("Ưu tiên 3", "Theo dõi, xử lý theo lịch chăm sóc"),
    4: ("Không cần xử lý", "Tiếp tục kiểm tra định kỳ"),
}


def advise(key: str, confident: bool, weather: WeatherSummary | None) -> dict:
    """Mức ưu tiên xử lý cho một chẩn đoán.

    ``confident`` là kết quả so độ tin cậy đã hiệu chỉnh của mô hình với ngưỡng chấp nhận tự động. Khi mô hình
    không đủ chắc, khuyến nghị luôn là xác minh lại - thời tiết không được dùng để "bù" cho một chẩn đoán yếu.
    """
    info = CLASS_INFO[key]
    current = pressure(key, weather) if weather is not None and key != "healthy" else None
    reasons = []
    if not confident:
        return {
            "priority": 0,
            "label": "Cần xác minh",
            "window": "Chụp lại ảnh rõ hơn hoặc gửi cán bộ kỹ thuật xem",
            "reasons": ["Độ tin cậy của mô hình dưới ngưỡng chấp nhận tự động."],
            "action": "Chưa nên xử lý theo kết quả này.",
            "pressure": current.as_dict() if current else None,
        }
    if key == "healthy":
        level = 4
        reasons.append("Không thấy dấu hiệu bệnh trên ảnh.")
        if weather is not None:
            top = pressure_for_all(weather)[0]
            if top.level == "cao":
                level = 3
                reasons.append(f"Thời tiết đang thuận lợi cho {top.name_vi.lower()} (áp lực {top.score:.0f}/100): nên kiểm tra vườn dày hơn.")
    else:
        points = info.severity + ({"thấp": 0, "trung bình": 1, "cao": 2}[current.level] if current else 0)
        level = 1 if points >= 5 else 2 if points >= 3 else 3
        reasons.append(f"Mức ảnh hưởng của bệnh: {('nhẹ', 'vừa', 'nặng')[info.severity - 1]}.")
        if current:
            reasons.append(f"Áp lực thời tiết {current.level} ({current.score:.0f}/100) - yếu tố chính: {current.driver}.")
        else:
            reasons.append("Chưa có số liệu thời tiết: mức ưu tiên chỉ dựa trên loại bệnh.")
    label, window = PRIORITIES[level]
    return {
        "priority": level,
        "label": label,
        "window": window,
        "reasons": reasons,
        "action": info.action_vi,
        "pressure": current.as_dict() if current else None,
    }
