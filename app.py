from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_CANDIDATES = [Path("p102_product_reviews.csv"), Path("aiml_product_reviews.csv")]
MODEL_ARTIFACT = Path("retailsense_sentiment_model_v2.0.joblib")

@st.cache_data
def load_and_prepare_data() -> pd.DataFrame:
    csv_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError("Place p102_product_reviews.csv or aiml_product_reviews.csv in the project root.")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    text_col = next(c for c in ["review_text", "text", "review", "comment"] if c in df.columns)
    label_col = next(c for c in ["sentiment", "label", "rating_sentiment"] if c in df.columns)
    cat_col = next((c for c in ["category", "product_category", "department"] if c in df.columns), None)
    date_col = next((c for c in ["review_date", "date", "created_at", "timestamp"] if c in df.columns), None)

    clean_df = pd.DataFrame({
        "review_text": df[text_col].fillna("").astype(str).str.strip(),
        "sentiment": df[label_col].fillna("neutral").astype(str).str.strip().str.lower(),
        "category": df[cat_col].fillna("Uncategorized").astype(str).str.strip() if cat_col else "General",
        "review_date": pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.date_range("2026-01-01", periods=len(df), freq="D"),
    })
    clean_df = clean_df[clean_df["review_text"] != ""].dropna(subset=["review_date"]).reset_index(drop=True)
    return clean_df

@st.cache_resource
def train_and_evaluate(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["review_text"],
        df["sentiment"],
        test_size=0.25,
        random_state=42,
        stratify=df["sentiment"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_ARTIFACT)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    metrics = {
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision (Weighted)": round(report["weighted avg"]["precision"], 4),
        "Recall (Weighted)": round(report["weighted avg"]["recall"], 4),
        "F1 Score (Weighted)": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }

    scored_df = df.copy()
    scored_df["predicted_sentiment"] = pipeline.predict(scored_df["review_text"])
    return metrics, report, scored_df

def main() -> None:
    st.set_page_config(page_title="RetailSense Sentiment Dashboard", layout="wide")
    st.title("RetailSense Pvt Ltd — Product Review Sentiment Dashboard")

    df = load_and_prepare_data()
    metrics, report, scored_df = train_and_evaluate(df)

    categories = ["All"] + sorted(scored_df["category"].unique().tolist())
    selected_cat = st.sidebar.selectbox("Filter by Category", categories)
    view_df = scored_df if selected_cat == "All" else scored_df[scored_df["category"] == selected_cat]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews", len(view_df))
    c2.metric("Held-Out Accuracy", f"{metrics['Accuracy']:.2%}")
    c3.metric("Weighted F1", f"{metrics['F1 Score (Weighted)']:.4f}")
    pos_share = (view_df["predicted_sentiment"] == "positive").mean() if len(view_df) else 0.0
    c4.metric("Positive Share", f"{pos_share:.1%}")

    st.subheader("1. Sentiment Trend Over Time")
    trend_df = (
        view_df.assign(period=view_df["review_date"].dt.to_period("W").dt.start_time)
        .groupby(["period", "predicted_sentiment"], as_index=False)
        .size()
        .rename(columns={"size": "review_count"})
    )
    fig_trend = px.line(
        trend_df,
        x="period",
        y="review_count",
        color="predicted_sentiment",
        markers=True,
        labels={"period": "Week", "review_count": "Reviews", "predicted_sentiment": "Sentiment"},
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("2. Sentiment Breakdown by Category")
    cat_df = (
        scored_df.groupby(["category", "predicted_sentiment"], as_index=False)
        .size()
        .rename(columns={"size": "review_count"})
    )
    fig_cat = px.bar(
        cat_df,
        x="category",
        y="review_count",
        color="predicted_sentiment",
        barmode="group",
        labels={"category": "Product Category", "review_count": "Reviews", "predicted_sentiment": "Sentiment"},
    )
    st.plotly_chart(fig_cat, use_container_width=True)

    st.subheader("3. Held-Out Evaluation Metrics")
    st.dataframe(pd.DataFrame([metrics]), use_container_width=True)

if __name__ == "__main__":
    main()
