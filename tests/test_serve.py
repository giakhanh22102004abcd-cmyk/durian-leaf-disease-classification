"""Ứng dụng: kiểm tra ảnh, quy trình năm bước, tổng hợp vườn và các đường API."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from durian_leaf.deep.taxonomy import CLASS_KEYS
from durian_leaf.env import risk
from durian_leaf.serve import api, quality, service
from durian_leaf.serve.predictor import ImageError, Prediction, decode_image, render_overlay, to_data_url


def leaf_like(size=(480, 640), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 220, (12, 16, 3), dtype=np.uint8)
    image = cv2.resize(small, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(image.astype(np.int16) + rng.integers(-25, 25, image.shape), 0, 255).astype(np.uint8)


def encode(image: np.ndarray, suffix=".jpg") -> bytes:
    return cv2.imencode(suffix, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1].tobytes()


class FakePredictor:
    """Thay mô hình ONNX: luôn trả về lớp và xác suất cho trước."""

    classes = list(CLASS_KEYS)
    size = 320
    threshold = 0.8
    card = {"accept_policy": {"text": "ngưỡng thử"}, "quality_limits": None}

    def __init__(self, key: str, probability: float) -> None:
        rest = (1 - probability) / (len(self.classes) - 1)
        self.probabilities = np.full(len(self.classes), rest, dtype=np.float32)
        self.probabilities[self.classes.index(key)] = probability

    def predict(self, image_rgb: np.ndarray) -> Prediction:
        class_map = np.zeros((len(self.classes), 10, 10), dtype=np.float32)
        class_map[self.probabilities.argmax(), 2:5, 3:6] = 4.0
        return Prediction(self.probabilities, class_map, cv2.resize(image_rgb, (320, 320)))


WET = {"available": True, "summary": risk.summarize(
    [{"date": f"2026-12-0{i}", "temp_mean": 28, "temp_max": 31, "rain_mm": 20, "humidity_mean": 93, "wet_hours": 15}
     for i in range(1, 8)]).as_dict()}


def test_decode_rejects_non_images_and_respects_size_cap():
    with pytest.raises(ImageError):
        decode_image(b"this is not an image")
    with pytest.raises(ImageError):
        decode_image(b"")
    assert decode_image(encode(leaf_like(), ".png")).shape == (480, 640, 3)
    assert max(decode_image(encode(leaf_like((3000, 4000)))).shape[:2]) == 2400


def test_quality_checks_flag_blurry_dark_and_tiny_photos():
    sharp = cv2.resize(leaf_like(), (320, 320))
    good = quality.assess(sharp, 640, 480)
    assert good["ok"] and [c["key"] for c in good["checks"]] == ["resolution", "sharpness", "brightness"]
    blurry = quality.assess(cv2.GaussianBlur(sharp, (0, 0), 12), 640, 480)
    assert not blurry["ok"] and not blurry["checks"][1]["ok"]
    dark = quality.assess((sharp * 0.1).astype(np.uint8), 640, 480)
    assert not dark["checks"][2]["ok"]
    tiny = quality.assess(sharp, 150, 150)
    assert not tiny["checks"][0]["ok"]
    custom = quality.assess(sharp, 640, 480, {"sharpness_min": 1e9})
    assert not custom["ok"]


def test_overlay_keeps_the_photo_aspect_ratio():
    image = leaf_like((900, 1200))
    attention = np.zeros((10, 10), dtype=np.float32)
    attention[4:6, 4:6] = 1.0
    overlay = render_overlay(image, attention, max_side=600)
    assert overlay.shape == (450, 600, 3) and overlay.dtype == np.uint8
    assert to_data_url(overlay).startswith("data:image/jpeg;base64,")


def test_confident_diagnosis_runs_all_five_steps():
    result = service.diagnose(FakePredictor("fruit_rot", 0.97), encode(leaf_like()), "trai.jpg", WET)
    assert result["prediction"]["key"] == "fruit_rot" and result["prediction"]["confident"]
    assert [step["step"] for step in result["trace"]] == [1, 2, 3, 4, 5]
    assert all(step["title"] and step["result"] and step["criterion"] for step in result["trace"])
    assert result["advice"]["priority"] == 1 and result["advice"]["pressure"]["level"] == "cao"
    assert len(result["top"]) == 5 and result["top"][0]["key"] == "fruit_rot"
    assert abs(sum(item["probability"] for item in result["top"]) - 1) < 0.05
    assert result["overlay"].startswith("data:image/jpeg;base64,") and result["image"] == {"width": 640, "height": 480}


def test_weather_never_rescues_a_weak_or_low_quality_diagnosis():
    weak = service.diagnose(FakePredictor("fruit_rot", 0.55), encode(leaf_like()), "a.jpg", WET)
    assert not weak["prediction"]["confident"] and weak["advice"]["priority"] == 0
    assert weak["trace"][2]["ok"] is False
    blurred = cv2.GaussianBlur(leaf_like(), (0, 0), 15)
    low_quality = service.diagnose(FakePredictor("fruit_rot", 0.99), encode(blurred), "b.jpg", WET)
    assert low_quality["prediction"]["passes_threshold"] and not low_quality["prediction"]["confident"]
    assert low_quality["advice"]["label"] == "Cần xem lại" and low_quality["trace"][0]["ok"] is False
    no_weather = service.diagnose(FakePredictor("fruit_rot", 0.97), encode(leaf_like()), "c.jpg", None)
    assert no_weather["advice"]["pressure"] is None and no_weather["advice"]["priority"] == 2


TECHNICAL_WORDS = (
    "xác suất", "ngưỡng", "mô hình", "lớp bệnh", "lớp kế tiếp", "fold", "hiệu chỉnh", "áp lực", "tác nhân", "phân vị", "huấn luyện",
    "dữ liệu", "Colletotrichum", "Phytophthora", "Rhizoctonia", "Phomopsis", "Cephaleuros", "stem blight", "canker",
)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in ("key", "overlay", "filename", "level", "source"):
                yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def test_every_condition_has_a_plain_explanation_for_growers():
    from durian_leaf.serve import plain

    assert set(plain.PLAIN) == set(CLASS_KEYS)
    for key in CLASS_KEYS:
        payload = service.class_payload(key)
        assert payload["name_vi"] and payload["cause"] and payload["signs"] and len(payload["actions"]) >= 3
        assert (len(payload["reasons"]) >= 3) == (key != "healthy")
        assert all(r["title"] and r["text"] and r["check"] and not r["likely"] for r in payload["reasons"])
        assert not {"name_en", "agent", "kind"} & set(payload)
        text = " ".join(_strings(payload)).lower()
        assert not [word for word in TECHNICAL_WORDS if word.lower() in text], key


def test_diagnosis_speaks_to_growers_without_model_jargon():
    block = service._weather_block(risk.summarize(
        [{"temp_mean": 28, "temp_max": 31, "rain_mm": 20, "humidity_mean": 93, "wet_hours": 15}] * 7))
    weather_data = {"available": True, **block}
    assert block["text"].startswith("7 ngày qua trời mưa nhiều, ẩm ướt") and len(block["facts"]) == 4
    assert all(item["text"] and item["level_text"] for item in block["pressures"])
    photo = encode(leaf_like())
    sure = service.diagnose(FakePredictor("fruit_rot", 0.97), photo, "a.jpg", weather_data, False)
    unsure = service.diagnose(FakePredictor("canker", 0.5), photo, "b.jpg", weather_data, False)
    healthy = service.diagnose(FakePredictor("healthy", 0.99), photo, "c.jpg", weather_data, False)
    blurred = service.diagnose(FakePredictor("thrips", 0.99), encode(cv2.GaussianBlur(leaf_like(), (0, 0), 15)),
                               "d.jpg", None, False)
    for result in (sure, unsure, healthy, blurred):
        text = " ".join(_strings(result)).lower()
        assert not [word for word in TECHNICAL_WORDS if word.lower() in text]
        assert result["prediction"]["certainty_text"] and result["advice"]["urgency_text"]
        assert result["advice"]["weather_text"] and result["advice"]["actions"] and result["advice"]["why"]
    assert sure["prediction"]["certainty_short"] == "Khá chắc" and sure["advice"]["label"] == "Làm ngay"
    assert "thối trái dễ lan nhanh" in sure["advice"]["weather_text"]
    assert unsure["prediction"]["certainty_short"] == "Chưa chắc" and unsure["advice"]["actions"][0].startswith("Chụp")
    assert healthy["advice"]["priority"] == 3 and "thăm vườn dày hơn" in healthy["advice"]["urgency_text"]
    assert blurred["prediction"]["certainty_short"] == "Ảnh chưa đủ rõ" and "ảnh bị mờ" in blurred["trace"][0]["result"]
    assert blurred["advice"]["weather_text"] == plain_no_region()
    # Thời tiết mưa ẩm đưa lý do "do mưa" lên đầu; thời tiết khô nóng đưa "thiếu nước" lên đầu.
    dry = service._weather_block(risk.summarize(
        [{"temp_mean": 31, "temp_max": 37, "rain_mm": 0, "humidity_mean": 55, "wet_hours": 1}] * 7))
    wet_blight = service.diagnose(FakePredictor("leaf_blight", 0.97), photo, "e.jpg", weather_data, False)
    dry_blight = service.diagnose(FakePredictor("leaf_blight", 0.97), photo, "f.jpg", {"available": True, **dry}, False)
    assert dry_blight["prediction"]["reasons"][0]["title"] == "Thiếu nước, nắng gắt"
    assert dry_blight["prediction"]["reasons"][0]["likely_text"] == (
        "Hợp với thời tiết vùng (mấy ngày qua khô, ít mưa, nắng nóng).")
    assert dry["text"].startswith("7 ngày qua trời khô, ít mưa, nắng nóng")
    drizzle = service._weather_block(risk.summarize(
        [{"temp_mean": 26, "temp_max": 30, "rain_mm": 1.5, "humidity_mean": 88, "wet_hours": 10}] * 7))
    assert drizzle["text"].startswith("7 ngày qua trời ẩm ướt, hay có mưa")     # 10 mm cả tuần thì không gọi là mưa nhiều
    assert not [item for item in drizzle["pressures"] if "mưa nhiều" in item["text"] or "mưa lớn" in item["text"]]
    assert [r["title"] for r in wet_blight["prediction"]["reasons"] if r["likely"]] == ["Rễ yếu vì đất úng", "Nấm tấn công"]
    assert len(dry_blight["prediction"]["reasons"]) == 6 and dry_blight["prediction"]["reasons_note"]


def test_grower_answers_become_facts_for_the_analysis():
    """Câu trả lời của người trồng (mưa, nắng, đất, phân bón...) là dữ kiện: xếp lý do và tính mức gấp."""
    from durian_leaf.serve import plain

    photo = encode(leaf_like())
    assert [q["key"] for q in plain.questions()] == ["rain", "sun", "soil", "feed", "spray", "canopy", "stage", "ants"]
    assert all(len(q["options"]) >= 2 and q["text"].endswith("?") for q in plain.questions())
    assert plain.clean_answers({"rain": "much", "soil": "lava", "bogus": "x"}) == {"rain": "much"}

    dry = {"rain": "none", "sun": "harsh", "soil": "dry", "feed": "long"}
    result = service.diagnose(FakePredictor("leaf_blight", 0.97), photo, "a.jpg", None, False, dry)
    reasons = result["prediction"]["reasons"]
    assert reasons[0]["title"] == "Thiếu nước, nắng gắt" and reasons[0]["likely"]
    assert reasons[0]["likely_text"] == (
        "Hợp với điều bà con cho biết (mấy ngày qua không mưa, nắng gắt, đất quanh gốc khô).")
    assert [r["title"] for r in reasons if r["unlikely"]] == ["Rễ yếu vì đất úng", "Nấm tấn công"]
    assert reasons[-1]["unlikely"] and "Ít khả năng" in reasons[-1]["likely_text"]
    assert result["prediction"]["analysis_text"].startswith("Theo các dữ kiện đang có, lý do hợp nhất là: thiếu nước")
    assert [fact["source"] for fact in result["facts_used"]] == ["Bà con cho biết"] * 4
    assert result["trace"][3]["title"] == "Vì sao cây bị?" and result["trace"][3]["ok"]
    assert result["advice"]["weather_source"] == "Theo điều bà con cho biết" and result["advice"]["pressure"]

    # "Nên làm gì" đi theo "Vì sao": sau các việc chung là việc riêng của tối đa hai lý do hợp dữ kiện.
    general = list(plain.PLAIN["leaf_blight"].actions)
    actions = result["advice"]["actions"]
    assert actions[: len(general)] == general
    assert actions[len(general)].startswith("Nếu đúng là thiếu nước, nắng gắt: tưới đẫm")
    assert len(actions) == len(general) + 2                        # thiếu nước; rồi thiếu kali (đã lâu chưa bón phân)
    assert not any("đất úng" in action for action in actions[len(general):])     # lý do ít khả năng không có việc

    # Không có dữ kiện nào: liệt kê lý do, không xếp hạng, và mời trả lời câu hỏi.
    bare = service.diagnose(FakePredictor("leaf_blight", 0.97), photo, "b.jpg", None, False)
    assert not any(r["likely"] or r["unlikely"] for r in bare["prediction"]["reasons"])
    assert bare["prediction"]["analysis_text"] == plain.ASK_MORE and bare["trace"][3]["ok"] is False
    assert bare["facts_used"] == [] and bare["advice"]["pressure"] is None and bare["advice"]["weather_source"] == ""
    assert bare["advice"]["actions"] == general                    # chưa có dữ kiện thì chưa thêm việc theo lý do

    # Vàng lá, đã lâu chưa bón phân: thiếu đạm, thiếu ma-giê có việc riêng; kết quả chưa chắc thì không thêm gì.
    yellow = service.diagnose(FakePredictor("yellow_leaf", 0.97), photo, "y.jpg", None, False, {"feed": "long"})
    assert any(a.startswith("Nếu đúng là thiếu đạm: khi đã chắc rễ còn khỏe") for a in yellow["advice"]["actions"])
    unsure = service.diagnose(FakePredictor("yellow_leaf", 0.40), photo, "u.jpg", None, False, {"feed": "long"})
    assert not any(a.startswith("Nếu đúng là") for a in unsure["advice"]["actions"])

    # Lời bà con về mưa thay cho thời tiết vùng khi tính mức gấp: thối trái + "mưa nhiều" là việc phải làm ngay,
    # cùng ảnh đó + "không mưa" thì chỉ cần làm trong tuần, dù số liệu vùng đang rất ẩm.
    rainy = service.diagnose(FakePredictor("fruit_rot", 0.97), photo, "c.jpg", None, False, {"rain": "much"})
    sunny = service.diagnose(FakePredictor("fruit_rot", 0.97), photo, "d.jpg", WET, False, {"rain": "none"})
    assert rainy["advice"]["priority"] == 1 and rainy["advice"]["pressure"]["level"] == "cao"
    assert sunny["advice"]["priority"] == 2 and sunny["advice"]["pressure"]["level"] == "thấp"
    assert sunny["prediction"]["reasons"][-1]["unlikely"]

    # Câu trả lời không bao giờ làm đổi kết quả xem ảnh hay cứu một kết quả chưa chắc.
    weak = service.diagnose(FakePredictor("fruit_rot", 0.55), photo, "e.jpg", None, False, {"rain": "much"})
    assert weak["prediction"]["probability"] == pytest.approx(0.55) and weak["advice"]["priority"] == 0
    assert weak["trace"][3]["result"].startswith("Chưa phân tích")


def test_observed_weather_convention_orders_wet_and_dry_conditions():
    much, little, none = (risk.observed_summary(level) for level in ("much", "little", "none"))
    assert much.wetness > little.wetness > none.wetness and none.dryness > little.dryness > much.dryness
    assert risk.pressure("anthracnose", much).level == "cao" and risk.pressure("anthracnose", none).level == "thấp"
    assert risk.pressure("thrips", none).level == "cao" and risk.pressure("thrips", much).level == "thấp"
    harsh = risk.observed_summary("none", harsh_sun=True)
    assert harsh.temp_max >= 36 and risk.pressure("leaf_blight", harsh).score > risk.pressure("leaf_blight", none).score
    soggy = risk.observed_summary("little", soggy_soil=True)
    assert soggy.waterlogging >= 0.8 and risk.pressure("yellow_leaf", soggy).level == "cao"
    based = risk.observed_summary("much", base=risk.summarize([{"temp_mean": 24, "temp_max": 27, "rain_mm": 0}] * 7))
    assert (based.temp_mean, based.temp_max, based.rain_days) == (24, 27, 5)


def plain_no_region() -> str:
    from durian_leaf.serve import plain

    return plain.NO_REGION


def test_orchard_summary_orders_tasks_by_priority():
    photo = encode(leaf_like())
    items = (
        [service.diagnose(FakePredictor("fruit_rot", 0.97), photo, f"r{i}.jpg", WET, False) for i in range(3)]
        + [service.diagnose(FakePredictor("algal_spot", 0.95), photo, f"a{i}.jpg", WET, False) for i in range(2)]
        + [service.diagnose(FakePredictor("healthy", 0.99), photo, f"h{i}.jpg", WET, False) for i in range(4)]
        + [service.diagnose(FakePredictor("canker", 0.50), photo, "x.jpg", WET, False)]
    )
    summary = service.orchard_summary(items)
    assert (summary["total"], summary["confident"], summary["need_review"]) == (10, 9, 1)
    assert summary["healthy"] == 4 and summary["diseased"] == 5 and summary["diseased_share"] == 0.5
    assert [task["key"] for task in summary["tasks"]] == ["fruit_rot", "algal_spot"]
    assert summary["tasks"][0]["priority"] == 1 and summary["tasks"][0]["count"] == 3
    assert summary["tasks"][0]["label"] == "Làm ngay" and summary["tasks"][0]["actions"] and summary["tasks"][0]["cause"]
    assert summary["text"] == "Trong 10 ảnh: 5 ảnh có bệnh hoặc sâu hại, 4 ảnh lá khỏe, 1 ảnh chưa rõ, cần chụp lại."
    assert summary["priorities"]["0"] == 1 and sum(summary["priorities"].values()) == 10
    assert service.orchard_summary([]) == {"total": 0}
    assert "overlay" not in items[0]


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "get_predictor", lambda: FakePredictor("anthracnose", 0.93))
    monkeypatch.setattr(service, "weather_payload", lambda region: WET if region else {"available": False})
    return TestClient(api.app)


def test_api_diagnose_batch_and_errors(client):
    photo = encode(leaf_like())
    response = client.post("/api/diagnose", files={"file": ("la.jpg", photo, "image/jpeg")}, data={"region": "vinh_long"})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"]["key"] == "anthracnose" and body["weather"]["available"] and len(body["trace"]) == 5
    asked = client.post(
        "/api/diagnose", files={"file": ("la.jpg", photo, "image/jpeg")},
        data={"region": "", "answers": '{"rain": "much", "canopy": "dense", "x": 1}'},
    ).json()
    assert asked["answers"] == {"rain": "much", "canopy": "dense"} and asked["prediction"]["reasons"][0]["likely"]
    broken = client.post("/api/diagnose", files={"file": ("la.jpg", photo, "image/jpeg")}, data={"answers": "{oops"})
    assert broken.status_code == 200 and broken.json()["answers"] == {}
    meta = client.get("/api/meta").json()
    assert len(meta["questions"]) == 8 and meta["classes"][0]["cause"] and "name_en" not in meta["classes"][0]

    bad = client.post("/api/diagnose", files={"file": ("note.txt", b"hello", "text/plain")})
    assert bad.status_code == 400 and "ảnh" in bad.json()["detail"]
    empty = client.post("/api/diagnose", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty.status_code == 400

    batch = client.post(
        "/api/batch",
        files=[("files", ("1.jpg", photo, "image/jpeg")), ("files", ("2.jpg", photo, "image/jpeg")),
               ("files", ("hong.jpg", b"xx", "image/jpeg"))],
        data={"region": ""},
    )
    assert batch.status_code == 200
    payload = batch.json()
    assert len(payload["items"]) == 2 and len(payload["errors"]) == 1 and payload["summary"]["total"] == 2
    assert payload["errors"][0]["filename"] == "hong.jpg"

    assert client.get("/api/weather", params={"region": "khong_co"}).status_code == 404
    assert client.get("/api/weather", params={"region": "vinh_long"}).json()["available"]


def test_forecast_pressure_speaks_about_the_days_ahead():
    """Phần dự báo nói "mấy ngày tới", phần đã qua nói "mấy ngày qua"; cùng mức và cùng yếu tố thời tiết."""
    from durian_leaf.serve import plain

    item = {"key": "anthracnose", "level": "cao", "driver": "ẩm ướt trên tán", "score": 6.0}
    numbers = {"rain_days": 5, "rain_total": 80.0, "humidity_mean": 88.0, "wet_hours": 10.0,
               "temp_mean": 27.0, "temp_max": 31.0, "waterlogging": 0.2, "days": 6}
    ahead = plain.pressure_payload(item, numbers, forecast=True)
    past = plain.pressure_payload(item, numbers)
    assert ahead["text"] == "Mấy ngày tới trời ẩm ướt, lá lâu khô nên thán thư dễ lan nhanh."
    assert past["text"].startswith("Mấy ngày qua trời ẩm ướt")
    assert ahead["level_text"] == past["level_text"] == "Dễ bùng phát"
    calm = plain.pressure_payload({**item, "level": "thấp"}, numbers, forecast=True)
    assert calm["text"] == "Thời tiết mấy ngày tới chưa thuận cho thán thư."
