"""Lớp thời tiết: tóm tắt số liệu, áp lực bệnh và luật mức ưu tiên."""

from __future__ import annotations

import pytest

from durian_leaf.deep.taxonomy import CLASS_INFO
from durian_leaf.env import risk, weather


def days(n=7, temp=28.0, humidity=80.0, rain=0.0, wet_hours=4, temp_max=None):
    return [
        {"date": f"2026-12-{i + 1:02d}", "is_forecast": False, "temp_mean": temp, "temp_max": temp_max or temp + 4,
         "temp_min": temp - 4, "rain_mm": rain, "humidity_mean": humidity, "wet_hours": wet_hours}
        for i in range(n)
    ]


WET = risk.summarize(days(humidity=93, rain=25, wet_hours=16))
DRY = risk.summarize(days(humidity=58, rain=0, wet_hours=0, temp=30, temp_max=37))


def test_summary_and_indices_stay_in_range():
    assert WET.days == 7 and WET.rain_days == 7 and WET.rain_total == 175
    for summary in (WET, DRY):
        for value in (summary.wetness, summary.dryness, summary.waterlogging):
            assert 0.0 <= value <= 1.0
    assert WET.wetness > 0.9 and WET.dryness == 0.0 and WET.waterlogging == 1.0
    assert DRY.dryness > 0.8 and DRY.wetness < 0.1
    with pytest.raises(ValueError):
        risk.summarize([{"date": "2026-12-01", "temp_mean": None}])


def test_pressure_follows_the_weather_each_disease_prefers():
    for key in ("algal_spot", "anthracnose", "phomopsis_spot", "rhizoctonia_blight", "pink_disease"):
        assert risk.pressure(key, WET).score > 65 > 35 > risk.pressure(key, DRY).score
        assert risk.pressure(key, WET).level == "cao"
    for key in ("thrips", "mealybug", "sooty_mold"):
        assert risk.pressure(key, DRY).score > risk.pressure(key, WET).score
    assert risk.pressure("healthy", WET).score == 0
    # Ngoài khoảng nhiệt độ thuận lợi thì áp lực về 0 dù rất ẩm.
    cold = risk.summarize(days(temp=12, humidity=95, rain=30, wet_hours=20))
    assert risk.pressure("anthracnose", cold).score == 0
    ranked = risk.pressure_for_all(WET)
    assert len(ranked) == len(risk.PROFILES) - 1 and [p.score for p in ranked] == sorted((p.score for p in ranked), reverse=True)
    assert all(0 <= p.score <= 100 and p.basis for p in ranked)


def test_more_rain_never_lowers_a_wet_disease_pressure():
    scores = [
        risk.pressure("algal_spot", risk.summarize(days(humidity=h, rain=r, wet_hours=w))).score
        for h, r, w in ((65, 0, 0), (75, 1, 4), (85, 5, 8), (92, 15, 14))
    ]
    assert scores == sorted(scores)


def test_low_confidence_always_means_verify_first():
    for key in CLASS_INFO:
        advice = risk.advise(key, confident=False, weather=WET)
        assert advice["priority"] == 0 and advice["label"] == "Cần xác minh"


def test_priority_combines_severity_and_weather():
    assert risk.advise("healthy", True, None)["priority"] == 4
    assert risk.advise("healthy", True, WET)["priority"] == 3            # thời tiết xấu: kiểm tra vườn dày hơn
    # Mức ảnh hưởng 3 + áp lực cao 2 = 5 -> ưu tiên 1; không có thời tiết -> 3 điểm -> ưu tiên 2.
    assert CLASS_INFO["fruit_rot"].severity == 3
    assert risk.advise("fruit_rot", True, WET)["priority"] == 1
    assert risk.advise("fruit_rot", True, None)["priority"] == 2
    assert risk.advise("fruit_rot", True, DRY)["priority"] == 2
    # Mức ảnh hưởng 1: thời tiết thuận lợi mới lên ưu tiên 2.
    assert CLASS_INFO["algal_spot"].severity == 1
    assert risk.advise("algal_spot", True, DRY)["priority"] == 3
    assert risk.advise("algal_spot", True, WET)["priority"] == 2
    advice = risk.advise("algal_spot", True, WET)
    assert advice["pressure"]["level"] == "cao" and advice["action"] == CLASS_INFO["algal_spot"].action_vi


def test_weather_payload_is_parsed_into_days():
    payload = {
        "current": {"time": "2026-12-02T10:00"},
        "daily": {
            "time": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "temperature_2m_mean": [27.0, 28.0, 29.0], "temperature_2m_max": [31.0, 32.0, 33.0],
            "temperature_2m_min": [24.0, 24.5, 25.0], "precipitation_sum": [0.0, 12.5, 3.0],
            "relative_humidity_2m_mean": [80, 90, 85],
        },
        "hourly": {
            "time": ["2026-12-01T00:00", "2026-12-01T01:00", "2026-12-02T00:00", "2026-12-02T01:00"],
            "relative_humidity_2m": [95, 70, 80, 85], "precipitation": [0.0, 0.0, 1.2, 0.0],
        },
    }
    parsed = weather._parse(payload)
    assert [day["is_forecast"] for day in parsed] == [False, False, True]
    assert [day["wet_hours"] for day in parsed] == [1, 1, 0]
    assert parsed[1]["rain_mm"] == 12.5 and parsed[2]["temp_max"] == 33.0
    with pytest.raises(weather.WeatherError):
        weather._parse({"daily": {}})
    assert len({region.key for region in weather.REGIONS}) == len(weather.REGIONS) >= 8
