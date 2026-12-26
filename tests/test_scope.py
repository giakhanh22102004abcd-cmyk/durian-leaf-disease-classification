"""Ảnh không có cây: học đầu nhận ra, mảnh ONNX đi kèm, và cách ứng dụng trả lời."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import sklearn.datasets

from durian_leaf import config
from durian_leaf.deep import scope
from durian_leaf.deep.taxonomy import CLASS_KEYS
from durian_leaf.serve import api, plain, service
from durian_leaf.serve.predictor import Predictor
from test_serve import WET, FakePredictor, _strings, encode, leaf_like

DISEASES = [plain.name(key) for key in CLASS_KEYS]


class StrangePredictor(FakePredictor):
    """Mô hình rất chắc về một bệnh, nhưng trong ảnh không có cây."""

    def predict(self, image_rgb):
        prediction = super().predict(image_rgb)
        prediction.in_scope = False
        return prediction


@pytest.fixture(scope="module")
def shipped() -> Predictor:
    return Predictor(api.MODEL_PATH, api.CARD_PATH)


def temple() -> np.ndarray:
    """Ảnh một ngôi chùa có sẵn trong scikit-learn: không có lá, trái, cành hay thân cây chụp gần."""
    path = Path(sklearn.datasets.__file__).parent / "images" / "china.jpg"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def test_sheet_is_cut_into_its_photos():
    rng = np.random.default_rng(0)
    sheet = np.full((640, 980, 3), 30, dtype=np.uint8)
    corners = [(20, 20), (20, 340), (20, 660), (330, 20), (330, 340)]
    for top, left in corners:
        sheet[top : top + 280, left : left + 300] = rng.integers(60, 255, (280, 300, 3))
    sheet[600:610, 700:760] = 255                                        # một dòng chữ nhỏ thì không phải ảnh
    assert [piece.shape for piece in scope.split_sheet(sheet)] == [(280, 300, 3)] * 5
    assert scope.split_sheet(np.full((400, 400, 3), 200, dtype=np.uint8)) == []


def test_head_separates_two_clouds_and_ignores_their_sizes():
    rng = np.random.default_rng(1)
    plants, things = rng.normal(0.6, 1.0, (900, 40)), rng.normal(-0.6, 1.0, (60, 40))
    head = scope.fit_head(plants, things, np.full(900, 0.5))
    assert (head.score(plants) > 0).mean() > 0.98 and (head.score(things) < 0).mean() > 0.98


def test_shipped_head_leaves_the_model_untouched(shipped):
    import onnxruntime as ort

    assert (config.MODELS_DIR / shipped.card["scope"]["file"]).stat().st_size < 10_000
    plain_session = ort.InferenceSession(str(api.MODEL_PATH), providers=["CPUExecutionProvider"])
    image = cv2.resize(temple(), (320, 320)).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    before = plain_session.run(["logits", "class_map"], {"image": image})
    after = shipped.session.run(["logits", "class_map"], {"image": image})
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def test_shipped_head_knows_samples_from_a_building(shipped):
    for path in sorted((config.PROJECT_ROOT / "web" / "samples").glob("*.jpg")):
        assert shipped.predict(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)).in_scope, path.name
    building = shipped.predict(temple())
    assert building.probabilities.max() > shipped.threshold                # một mình mô hình thì đã gọi tên bệnh
    assert not building.in_scope


def test_a_photo_without_a_plant_gets_no_disease_name():
    photo = encode(leaf_like())
    result = service.diagnose(StrangePredictor("gummosis", 0.99), photo, "cho.jpg", WET, True, {"rain": "much"})
    prediction = result["prediction"]
    assert prediction["in_scope"] is False and not prediction["confident"]
    assert prediction["key"] is None and prediction["probability"] is None and result["top"] == []
    assert "overlay" not in result and result["answers"] == {"rain": "much"}
    assert [step["step"] for step in result["trace"]] == [1, 2, 3, 4, 5] and not any(s["ok"] for s in result["trace"])
    assert result["advice"]["priority"] == 0 and result["advice"]["actions"][0].startswith("Chụp một lá")
    text = " ".join(_strings(result)).lower()
    assert not [name for name in DISEASES if name.lower() in text]


def test_the_grower_can_insist_but_the_answer_stays_a_reference():
    photo = encode(leaf_like())
    insisted = service.diagnose(StrangePredictor("gummosis", 0.99), photo, "than.jpg", WET, trusted=True)
    prediction = insisted["prediction"]
    assert prediction["key"] == "gummosis" and prediction["trusted"] and not prediction["confident"]
    assert prediction["certainty_short"] == "Chỉ để tham khảo" and insisted["advice"]["priority"] == 0
    assert not insisted["trace"][0]["ok"] and not insisted["trace"][2]["ok"]
    # Ảnh có cây thì lời khẳng định không đổi gì.
    ordinary = service.diagnose(FakePredictor("gummosis", 0.99), photo, "than.jpg", WET, trusted=True)
    assert ordinary["prediction"]["confident"] and not ordinary["prediction"]["trusted"]


def test_orchard_counts_photos_without_a_plant_apart():
    photo = encode(leaf_like())
    items = [
        service.diagnose(FakePredictor("algal_spot", 0.95), photo, "a.jpg", WET, False),
        service.diagnose(FakePredictor("canker", 0.50), photo, "b.jpg", WET, False),
        service.diagnose(StrangePredictor("thrips", 0.99), photo, "c.jpg", WET, False),
    ]
    summary = service.orchard_summary(items)
    assert (summary["confident"], summary["need_review"], summary["strange"]) == (1, 2, 1)
    assert summary["text"].endswith("0 ảnh lá khỏe, 1 ảnh chưa rõ, cần chụp lại, 1 ảnh không nhận ra cây.")
    assert [task["key"] for task in summary["tasks"]] == ["algal_spot"]


def test_api_passes_the_growers_word_on(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api, "get_predictor", lambda: StrangePredictor("thrips", 0.99))
    client, photo = TestClient(api.app), encode(leaf_like())
    ask = lambda **data: client.post("/api/diagnose", files={"file": ("x.jpg", photo, "image/jpeg")}, data=data).json()  # noqa: E731
    assert ask()["prediction"]["key"] is None and ask(trust="0")["prediction"]["key"] is None
    assert ask(trust="1")["prediction"]["key"] == "thrips"


def test_published_numbers_come_from_the_report():
    """Số trong README và thẻ mô hình phải là số của ``reports/outside.json``."""
    report = json.loads((config.REPORTS_DIR / "outside.json").read_text(encoding="utf-8"))
    card = json.loads(api.CARD_PATH.read_text(encoding="utf-8"))
    tested = report["scope"]["tested"]
    assert card["scope"]["tested"] == tested and card["scope"]["threshold"] == report["scope"]["threshold"]
    readme = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    everyday, durians = tested["everyday_photos"], tested["durian_photos"].values()
    away, shown = sum(d["turned_away"] for d in durians), sum(d["n"] for d in durians)
    for number in (plain.percent(everyday["named_before"], 1), plain.percent(everyday["named_after"], 1),
                   f"{away} trên {shown:,}".replace(",", "."),
                   *(plain.percent(orchard["healthy_or_sick"], 1) for orchard in report["orchards"].values())):
        assert number in readme, number
