"""Máy chủ web: API chẩn đoán và giao diện tĩnh trong ``web/``.

Chạy: ``python -m uvicorn durian_leaf.serve.api:app --app-dir src --port 8532``

Các đường dẫn:

- ``GET  /api/meta``      - mô hình, danh sách lớp, vùng trồng, ảnh mẫu;
- ``GET  /api/weather``   - thời tiết và áp lực bệnh của một vùng (``?region=<khóa>``);
- ``POST /api/diagnose``  - một ảnh (``file``) + ``region`` -> chẩn đoán, vùng chú ý, khuyến nghị; ảnh không có cây thì
  nói vậy chứ không gọi tên bệnh, gửi kèm ``trust=1`` để vẫn xem khi đó đúng là sầu riêng;
- ``POST /api/batch``     - nhiều ảnh (``files``) của một vườn -> từng ảnh + bảng tổng hợp;
- ``GET  /api/evidence``  - số liệu đánh giá mô hình (đọc từ ``reports/evidence.json``).

Ảnh tải lên chỉ nằm trong bộ nhớ trong lúc xử lý, không ghi ra đĩa.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import config
from ..deep.taxonomy import CLASSES
from ..env import weather
from . import plain, service
from .predictor import ImageError, Predictor

MODEL_PATH = config.MODELS_DIR / "durian_v3.onnx"     # bản 3: 16 lớp, học bốn bộ ảnh (bước 8)
CARD_PATH = config.MODELS_DIR / "durian_v3.json"
EVIDENCE_PATH = config.REPORTS_DIR / "evidence.json"
WEB_DIR = config.PROJECT_ROOT / "web"
SAMPLES_DIR = WEB_DIR / "samples"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_BATCH_FILES = 60

app = FastAPI(title="Chẩn đoán bệnh sầu riêng", docs_url="/api/docs", redoc_url=None)


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    if not MODEL_PATH.exists() or not CARD_PATH.exists():
        raise HTTPException(status_code=503, detail="Chưa có mô hình: cần models/durian_v3.onnx và durian_v3.json.")
    return Predictor(MODEL_PATH, CARD_PATH)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


async def _read_upload(upload: UploadFile) -> bytes:
    data = await upload.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Ảnh {upload.filename} lớn hơn 15 MB.")
    if not data:
        raise HTTPException(status_code=400, detail=f"Tệp {upload.filename} rỗng.")
    return data


def _parse_answers(raw: str) -> dict:
    """Câu trả lời của người trồng (chuỗi JSON ``{"rain": "much", ...}``); sai định dạng thì coi như chưa trả lời."""
    try:
        return plain.clean_answers(json.loads(raw)) if raw else {}
    except (ValueError, TypeError):
        return {}


@app.get("/api/meta")
def meta() -> dict:
    predictor = get_predictor()
    card = predictor.card
    headline = card.get("headline", {})
    samples = _read_json(SAMPLES_DIR / "samples.json").get("samples", [])
    return {
        "model": {
            "n_classes": len(predictor.classes), "accept_threshold": predictor.threshold,
            "accept_text": f"Công cụ chỉ tự kết luận khi độ chắc từ {plain.percent(predictor.threshold)} trở lên.",
            "headline": headline, "trust": plain.trust(headline),
            "limits": plain.limits(len(predictor.classes), card.get("scope")),
            "trained": card.get("trained"), "stub": bool(card.get("stub")),
        },
        "classes": [
            {**service.class_payload(item.key), "sources": list(item.sources)}
            for item in CLASSES if item.key in predictor.classes
        ],
        "regions": [
            {"key": region.key, "name": region.name, "note": region.note} for region in weather.REGIONS
        ],
        "questions": plain.questions(),
        "samples": [
            {"file": item["file"], "key": item["key"], "name_vi": plain.name(item["key"])}
            for item in samples if item.get("key") in plain.PLAIN
        ],
        "limits": {"max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024), "max_batch_files": MAX_BATCH_FILES},
    }


@app.get("/api/weather")
async def weather_endpoint(region: str) -> dict:
    if region not in weather.REGION_BY_KEY:
        raise HTTPException(status_code=404, detail="Không có vùng trồng này.")
    return await run_in_threadpool(service.weather_payload, region)


@app.post("/api/diagnose")
async def diagnose(
    file: UploadFile = File(...), region: str = Form(""), answers: str = Form(""), trust: str = Form("")
) -> dict:
    predictor = get_predictor()
    data = await _read_upload(file)
    weather_data = await run_in_threadpool(service.weather_payload, region) if region else None
    try:
        result = await run_in_threadpool(
            service.diagnose, predictor, data, file.filename or "ảnh", weather_data, True, _parse_answers(answers),
            trust == "1",
        )
    except ImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    result["weather"] = weather_data
    return result


@app.post("/api/batch")
async def batch(files: list[UploadFile] = File(...), region: str = Form(""), answers: str = Form("")) -> dict:
    predictor = get_predictor()
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=413, detail=f"Mỗi lần quét tối đa {MAX_BATCH_FILES} ảnh.")
    weather_data = await run_in_threadpool(service.weather_payload, region) if region else None
    items, errors, facts = [], [], _parse_answers(answers)
    for upload in files:
        try:
            data = await _read_upload(upload)
            items.append(
                await run_in_threadpool(
                    service.diagnose, predictor, data, upload.filename or "ảnh", weather_data, False, facts
                )
            )
        except (ImageError, HTTPException) as error:
            errors.append({"filename": upload.filename, "error": getattr(error, "detail", None) or str(error)})
    return {"items": items, "errors": errors, "summary": service.orchard_summary(items), "weather": weather_data}


@app.get("/api/evidence")
def evidence() -> JSONResponse:
    data = _read_json(EVIDENCE_PATH)
    if not data:
        raise HTTPException(status_code=404, detail="Chưa có số liệu đánh giá (reports/evidence.json).")
    return JSONResponse(data)


if (config.REPORTS_DIR / "figures").exists():
    app.mount("/figures", StaticFiles(directory=config.REPORTS_DIR / "figures"), name="figures")
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
