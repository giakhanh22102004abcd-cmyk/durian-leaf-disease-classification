"""Exercise the shipped ONNX weights and API together, offline on CPU."""

from pathlib import Path

from fastapi.testclient import TestClient

from durian_leaf.serve.api import app


def test_v3_sample_prediction():
    image = Path(__file__).resolve().parents[1] / "web/samples/anthracnose.jpg"
    with TestClient(app) as client:
        meta = client.get("/api/meta")
        meta.raise_for_status()
        model = meta.json()["model"]
        assert not model["stub"]
        assert model["n_classes"] == len(meta.json()["classes"]) == 16
        assert model["accept_threshold"] == 0.76

        response = client.post("/api/diagnose", files={"file": (image.name, image.read_bytes(), "image/jpeg")})
        response.raise_for_status()
        result = response.json()
        prediction = result["prediction"]
        assert prediction["key"] == "anthracnose"
        assert model["accept_threshold"] <= prediction["probability"] <= 1
        assert result["overlay"].startswith("data:image/jpeg;base64,")
