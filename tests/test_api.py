from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_analyze_endpoint():
    resp = client.post("/analyze", json={"text": "I really enjoyed this!"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sentiment"]["label"] in {"positive", "negative", "neutral", "uncertain"}


def test_batch_endpoint():
    resp = client.post("/analyze/batch", json={"texts": ["Great!", "Awful."]})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 2


def test_batch_too_large_rejected():
    resp = client.post("/analyze/batch", json={"texts": ["x"] * 1000})
    assert resp.status_code == 400
