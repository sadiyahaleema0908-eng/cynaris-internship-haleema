from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "healthy", "model_version": "2.0.0"}

def test_single_predict_endpoint():
    payload = {"category": "Beauty", "review_text": "Gentle moisturizer, works very well."}
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["category"] == "Beauty"
    assert body["predicted_sentiment"] in {"positive", "neutral", "negative"}
    assert 0.0 <= body["confidence"] <= 1.0

def test_batch_predict_endpoint():
    payload = {
        "reviews": [
            {"category": "Electronics", "review_text": "Battery life is solid."},
            {"category": "Toys", "review_text": "Broke immediately after opening."},
        ]
    }
    res = client.post("/predict/batch", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert all("predicted_sentiment" in item and "confidence" in item for item in body["predictions"])
