"""Quy trình ra quyết định của ứng dụng: từ một ảnh đến một khuyến nghị có ghi rõ căn cứ.

Năm bước, mỗi bước có tiêu chí đo được và được trả về trong ``trace`` để giao diện hiển thị:

1. **Kiểm tra ảnh** - trong ảnh có cây không; độ phân giải, độ nét, độ sáng so với vùng giá trị của ảnh huấn luyện.
   Ảnh không có cây thì dừng ở đây: không gọi tên bệnh, trừ khi người gửi nói rõ đó đúng là sầu riêng.
2. **Nhận diện** - mô hình cho xác suất đã hiệu chỉnh (chia nhiệt độ) của từng lớp.
3. **Ngưỡng tin cậy** - chỉ kết luận tự động khi ảnh đạt bước 1 và xác suất cao nhất vượt ngưỡng chấp nhận;
   ngưỡng được chọn trên dự đoán ngoài fold để nhóm vượt ngưỡng đạt độ chính xác mục tiêu.
4. **Thời tiết vùng trồng** - áp lực của đúng bệnh đó trong 7 ngày gần nhất (luật, không phải mô hình học).
5. **Mức ưu tiên** - ghép mức ảnh hưởng của bệnh với áp lực thời tiết.

Thời tiết không bao giờ làm thay đổi xác suất của mô hình ảnh.

Kết quả trả về là để **người trồng** đọc: mọi chữ lấy từ ``plain`` (tên bệnh theo cách gọi ở vườn, vì sao cây bị,
việc nên làm, gấp hay chưa). Tên khoa học, tên lớp và các thuật ngữ của mô hình không đi ra giao diện.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ..deep.taxonomy import CLASS_INFO
from ..env import risk, weather
from . import plain, quality
from .predictor import Prediction, Predictor, decode_image, render_overlay, to_data_url

TOP_K = 5
PAST_DAYS = 7


def class_payload(key: str, facts: dict | None = None) -> dict:
    """Một tình trạng, nói bằng lời của người trồng; có dữ kiện thì các lý do được xếp theo dữ kiện."""
    return plain.class_payload(key, facts)


def weather_payload(region_key: str | None) -> dict:
    """Thời tiết và áp lực bệnh của một vùng; không ném lỗi - ``available`` cho biết có số liệu hay không."""
    region = weather.REGION_BY_KEY.get(region_key or "")
    if region is None:
        return {"available": False, "reason": "Chưa chọn vùng trồng."}
    try:
        days = weather.fetch_daily(region.latitude, region.longitude, past_days=PAST_DAYS)
    except weather.WeatherError as error:
        return {"available": False, "reason": str(error), "region": {"key": region.key, "name": region.name}}
    past = [day for day in days if not day["is_forecast"]][-PAST_DAYS:]
    ahead = [day for day in days if day["is_forecast"]]
    payload = {
        "available": True,
        "region": {"key": region.key, "name": region.name, "note": region.note},
        "days": days,
        **_weather_block(risk.summarize(past)),
        "source": "Open-Meteo",
    }
    if ahead:
        payload["outlook"] = _weather_block(risk.summarize(ahead), forecast=True)
    return payload


def _weather_block(summary: risk.WeatherSummary, forecast: bool = False) -> dict:
    """Số liệu tóm tắt, mức thuận lợi cho từng bệnh và câu nói bằng lời thường của một cửa sổ thời tiết."""
    numbers = summary.as_dict()
    pressures = [plain.pressure_payload(item.as_dict(), numbers, forecast) for item in risk.pressure_for_all(summary)]
    return {"summary": numbers, "pressures": pressures, **plain.weather_words(numbers, pressures, forecast)}


def _summary_from(weather_data: dict | None) -> risk.WeatherSummary | None:
    if not weather_data or not weather_data.get("available"):
        return None
    fields = weather_data["summary"]
    return risk.WeatherSummary(
        **{name: fields[name] for name in ("days", "temp_mean", "temp_max", "humidity_mean", "rain_days",
                                            "rain_total", "wet_hours")}
    )


def _strange_photo(filename: str, width: int, height: int, checks: dict, threshold: float, answers: dict) -> dict:
    """Kết quả cho ảnh không có cây: cùng khuôn với một chẩn đoán, nhưng không có tên bệnh nào trong đó."""
    return {
        "filename": filename,
        "image": {"width": width, "height": height},
        "quality": {"ok": checks["ok"], "checks": checks["checks"]},
        "prediction": {
            "key": None, "name_vi": plain.STRANGE_NAME, "part": "", "probability": None, "confident": False,
            "in_scope": False, "passes_threshold": False, "threshold": threshold, "reasons": [], "reasons_note": "",
            "certainty_short": plain.STRANGE_SHORT, "certainty_text": plain.STRANGE_TEXT,
        },
        "top": [],
        "advice": {
            "priority": 0, "label": "Cần chụp lại", "urgency_text": plain.STRANGE_URGENCY, "weather_text": "",
            "weather_source": "", "why": [plain.STRANGE_TEXT], "actions": list(plain.STRANGE_ACTIONS), "pressure": None,
        },
        "facts_used": [],
        "answers": answers,
        "trace": plain.strange_trace(threshold),
    }


def diagnose(
    predictor: Predictor, data: bytes, filename: str, weather_data: dict | None, with_overlay: bool = True,
    answers: dict | None = None, trusted: bool = False,
) -> dict:
    """Chẩn đoán một ảnh. Ném ``predictor.ImageError`` nếu tệp không phải ảnh.

    ``answers``: câu trả lời của người trồng cho ``plain.QUESTIONS`` (mưa, nắng, đất, phân bón, tán cây...). Chúng là
    dữ kiện để xếp các lý do "vì sao cây bị"; riêng câu trả lời về mưa còn thay cho thời tiết vùng khi tính mức gấp.
    ``trusted``: người gửi khẳng định đây đúng là ảnh sầu riêng, nên công cụ vẫn xem ảnh nó không nhận ra cây; kết quả khi
    đó chỉ để tham khảo, không bao giờ là kết luận.
    """
    started = time.perf_counter()
    image = decode_image(data)
    height, width = image.shape[:2]
    prediction: Prediction = predictor.predict(image)
    card = predictor.card
    checks = quality.assess(prediction.square, width, height, card.get("quality_limits"))
    if not (prediction.in_scope or trusted):
        result = _strange_photo(filename, width, height, checks, predictor.threshold, plain.clean_answers(answers))
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
        return result

    order = np.argsort(prediction.probabilities)[::-1]
    top_key = predictor.classes[int(order[0])]
    second_key = predictor.classes[int(order[1])]
    top_probability = float(prediction.probabilities[order[0]])
    passes_threshold = top_probability >= predictor.threshold
    doubted = not prediction.in_scope           # chỉ còn tới đây khi người gửi khẳng định đó là ảnh sầu riêng
    confident = bool(checks["ok"] and passes_threshold and not doubted)
    answers = plain.clean_answers(answers)
    regional = _summary_from(weather_data)
    if "rain" in answers:                       # điều bà con tự thấy ở vườn được ưu tiên hơn số liệu của vùng
        summary = risk.observed_summary(
            answers["rain"], answers.get("sun") == "harsh", answers.get("soil") == "soggy", regional
        )
        weather_source = "Theo điều bà con cho biết"
    else:
        summary = regional
        region_name = ((weather_data or {}).get("region") or {}).get("name")
        weather_source = f"Theo thời tiết vùng {region_name}" if region_name else "Theo thời tiết vùng đã chọn"
    numbers = summary.as_dict() if summary is not None else None
    facts = plain.gather_facts(answers, regional.as_dict() if regional is not None else None)
    watch = None
    if summary is not None and top_key == "healthy":
        watch = plain.pressure_payload(risk.pressure_for_all(summary)[0].as_dict(), numbers)
    advice = plain.advice_payload(
        risk.advise(top_key, confident, summary), top_key, numbers, watch, weather_source
    )
    condition = class_payload(top_key, facts)
    if confident and top_key != "healthy":       # "Nên làm gì" đi theo "Vì sao": thêm việc của các lý do hợp dữ kiện
        advice["actions"] = advice["actions"] + plain.reason_actions(condition["reasons"])
    certainty_short, certainty_text = plain.certainty(
        top_key, second_key, top_probability, predictor.threshold, checks["ok"],
        card.get("headline", {}).get("selective_accuracy"), doubted,
    )
    trace = plain.trace(
        quality_ok=checks["ok"], failed=[check["value"] for check in checks["checks"] if not check["ok"]],
        top_key=top_key, probability=top_probability, threshold=predictor.threshold, passes=passes_threshold,
        confident=confident, doubted=doubted, n_classes=len(predictor.classes), has_facts=bool(facts),
        analysis=condition["analysis_text"], advice=advice,
    )
    result = {
        "filename": filename,
        "image": {"width": width, "height": height},
        "quality": {"ok": checks["ok"], "checks": checks["checks"]},
        "prediction": {
            **condition, "probability": top_probability, "confident": confident,
            "in_scope": not doubted, "trusted": doubted,
            "passes_threshold": passes_threshold, "threshold": predictor.threshold,
            "certainty_short": certainty_short, "certainty_text": certainty_text,
        },
        "top": [
            {"key": predictor.classes[int(i)], "name_vi": plain.name(predictor.classes[int(i)]),
             "probability": float(prediction.probabilities[i])}
            for i in order[:TOP_K]
        ],
        "advice": advice,
        "facts_used": plain.facts_used(facts),
        "answers": answers,
        "trace": trace,
    }
    if with_overlay:
        result["overlay"] = to_data_url(render_overlay(image, prediction.attention()))
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result


def orchard_summary(items: list[dict]) -> dict:
    """Tổng hợp một lô ảnh của cùng một vườn: tỷ lệ từng bệnh, số ảnh cần xác minh, việc cần làm trước."""
    total = len(items)
    if total == 0:
        return {"total": 0}
    confident = [item for item in items if item["prediction"]["confident"]]
    strange = sum(item["prediction"].get("in_scope") is False for item in items)
    counts = Counter(item["prediction"]["key"] for item in confident)
    diseased = sum(count for key, count in counts.items() if key != "healthy")
    by_class = [
        {"key": key, "name_vi": plain.name(key), "count": count, "share": count / total,
         "severity": CLASS_INFO[key].severity}
        for key, count in counts.most_common()
    ]
    priorities = Counter(item["advice"]["priority"] for item in items)
    urgent = sorted(
        (item for item in confident if item["advice"]["priority"] in (1, 2)),
        key=lambda item: (item["advice"]["priority"], -item["prediction"]["probability"]),
    )
    tasks: dict[str, dict] = {}
    for item in urgent:
        key = item["prediction"]["key"]
        task = tasks.setdefault(
            key,
            {"key": key, "name_vi": plain.name(key), "priority": item["advice"]["priority"],
             "label": item["advice"]["label"], "urgency_text": item["advice"]["urgency_text"],
             "cause": item["prediction"]["cause"], "actions": item["advice"]["actions"], "count": 0, "files": []},
        )
        if item["advice"]["priority"] < task["priority"]:
            task.update(priority=item["advice"]["priority"], label=item["advice"]["label"],
                        urgency_text=item["advice"]["urgency_text"])
        task["count"] += 1
        task["files"].append(item["filename"])
    return {
        "total": total,
        "text": plain.orchard_text(total, diseased, counts.get("healthy", 0), total - len(confident), strange),
        "confident": len(confident),
        "need_review": total - len(confident),
        "strange": strange,
        "healthy": counts.get("healthy", 0),
        "diseased": diseased,
        "diseased_share": diseased / total,
        "by_class": by_class,
        "priorities": {str(level): priorities.get(level, 0) for level in (1, 2, 3, 4, 0)},
        "tasks": sorted(tasks.values(), key=lambda task: (task["priority"], -task["count"])),
    }
