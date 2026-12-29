from pathlib import Path
from typing import List
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

MODEL_PATH = Path("retailsense_sentiment_model_v2.0.joblib")

app = FastAPI(
    title="RetailSense Sentiment Analysis API",
    description="Predicts product review sentiment (positive, neutral, negative) with confidence scores.",
    version="2.0.0",
)

model = joblib.load(MODEL_PATH)

class ReviewRequest(BaseModel):
    review_text: str = Field(..., min_length=1, description="Customer review text")
    category: str = Field(default="General", description="Product category")

class BatchReviewRequest(BaseModel):
    reviews: List[ReviewRequest] = Field(..., min_length=1, description="List of reviews to score")

@app.get("/health")
def health_check() -> dict:
    return {"status": "healthy", "model_version": "2.0.0"}

@app.post("/predict")
def predict_sentiment(item: ReviewRequest) -> dict:
    text = item.review_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="review_text cannot be empty")
    pred = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    return {
        "category": item.category,
        "review_text": text,
        "predicted_sentiment": str(pred),
        "confidence": round(float(max(probs)), 4),
    }

@app.post("/predict/batch")
def predict_batch(payload: BatchReviewRequest) -> dict:
    texts = [r.review_text.strip() for r in payload.reviews]
    if any(not t for t in texts):
        raise HTTPException(status_code=400, detail="All reviews must contain non-empty text")
    preds = model.predict(texts)
    probs = model.predict_proba(texts)
    predictions = [
        {
            "category": req.category,
            "review_text": text,
            "predicted_sentiment": str(pred),
            "confidence": round(float(max(prob)), 4),
        }
        for req, text, pred, prob in zip(payload.reviews, texts, preds, probs)
    ]
    return {"count": len(predictions), "predictions": predictions}

def run_10_sample_verification() -> pd.DataFrame:
    client = TestClient(app)
    unseen_samples = [
        {"category": "Home & Kitchen", "review_text": "Sturdy ceramic dinnerware set, arrived well packed and looks great."},
        {"category": "Furniture", "review_text": "Chair leg wobbled out of the box and two screws were missing."},
        {"category": "Electronics", "review_text": "Battery life is average, does the job for basic daily use."},
        {"category": "Beauty", "review_text": "Gentle moisturizer with zero irritation, definitely buying again!"},
        {"category": "Grocery", "review_text": "Package seal was torn and coffee beans tasted stale."},
        {"category": "Books", "review_text": "Well-written guide with clear examples, finished in two days."},
        {"category": "Clothing", "review_text": "Fabric shrinks slightly after washing, fit is okay otherwise."},
        {"category": "Sports", "review_text": "Yoga mat grips well on hardwood floors and has zero odor."},
        {"category": "Toys", "review_text": "Plastic cracked within ten minutes of opening, very disappointed."},
        {"category": "Auto", "review_text": "Standard trunk organizer, fits fine in a midsize sedan."},
    ]

    rows = []
    for sample in unseen_samples:
        resp = client.post("/predict", json=sample)
        assert resp.status_code == 200, f"API Error: {resp.text}"
        rows.append(resp.json())

    results_df = pd.DataFrame(rows)
    results_df.to_csv("retailsense_w4_10sample_verification.csv", index=False)
    print("\n=== RetailSense FastAPI 10-Sample Verification Results ===")
    print(results_df.to_string(index=False))
    return results_df

if __name__ == "__main__":
    run_10_sample_verification()
