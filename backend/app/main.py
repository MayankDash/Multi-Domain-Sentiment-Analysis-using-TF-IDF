from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .datasets import (
    AMAZON_CSV,
    IMDB_ROOT,
    TWITTER_CSV,
    build_merged_dataset,
    dataset_quality_report,
    load_twitter,
    save_processed_dataset,
)
from .pipeline import build_dashboard_payload, parse_csv_reviews, predict_review
from .schemas import AnalyzeRequest, PredictResponse, ReviewInput


app = FastAPI(title="Text Mining API", version="1.0.0")


def _bootstrap_payload() -> tuple[dict[str, object], str, list[dict[str, str]] | None]:
    try:
        twitter_df = load_twitter(sample_size=120000, read_rows=1600000).dataframe
        records = twitter_df.to_dict(orient="records")
        return build_dashboard_payload(reviews=records, dataset_name="twitter-1600000-train"), "twitter-1600000-train", records
    except Exception:
        payload = build_dashboard_payload()
        return payload, str(payload.get("summary", {}).get("datasetName", "sample dataset")), None


bootstrap_payload, bootstrap_dataset_name, bootstrap_reviews = _bootstrap_payload()
active_payload: dict[str, object] = bootstrap_payload
active_dataset_name: str = bootstrap_dataset_name
active_reviews: list[dict[str, str]] | None = bootstrap_reviews

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/dashboard")
def dashboard() -> dict[str, object]:
    return active_payload


@app.get("/api/datasets/status")
def dataset_status() -> dict[str, object]:
    return {
        "imdbAvailable": IMDB_ROOT.exists(),
        "amazonAvailable": AMAZON_CSV.exists(),
        "twitterAvailable": TWITTER_CSV.exists(),
        "activeDataset": active_dataset_name,
    }


@app.post("/api/datasets/build")
def build_from_raw(
    mode: Literal["merged", "twitter-only"] = "merged",
) -> dict[str, object]:
    global active_payload, active_dataset_name, active_reviews

    if mode == "twitter-only":
        dataset = load_twitter(sample_size=150000, read_rows=1600000).dataframe
        dataset_name = "twitter-1600000-train"
        output_file_name = "twitter_1600000_processed.csv"
    else:
        dataset = build_merged_dataset(imdb_per_label=9000, amazon_size=35000, twitter_size=70000)
        dataset_name = "imdb+amazon+twitter"
        output_file_name = "merged_reviews.csv"

    if dataset.empty:
        raise HTTPException(status_code=400, detail="Processed dataset is empty. Check raw dataset files.")

    quality = dataset_quality_report(dataset)
    output_path = save_processed_dataset(dataset, file_name=output_file_name)

    records = dataset.to_dict(orient="records")
    active_reviews = records
    active_dataset_name = dataset_name
    active_payload = build_dashboard_payload(reviews=records, dataset_name=active_dataset_name)

    return {
        "dataset": active_dataset_name,
        "mode": mode,
        "quality": quality,
        "processedPath": str(output_path),
    }


@app.get("/api/datasets/quality")
def dataset_quality() -> dict[str, object]:
    if active_reviews is None:
        payload = build_merged_dataset()
        quality = dataset_quality_report(payload)
        return {
            "dataset": "imdb+amazon+twitter",
            "quality": quality,
        }

    import pandas as pd

    frame = pd.DataFrame(active_reviews)
    quality = dataset_quality_report(frame)
    return {
        "dataset": active_dataset_name,
        "quality": quality,
    }


@app.post("/api/dashboard/upload")
async def upload_dashboard(file: UploadFile = File(...)) -> dict[str, object]:
    global active_payload, active_dataset_name, active_reviews

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    content = await file.read()
    reviews = parse_csv_reviews(content)
    if not reviews:
        raise HTTPException(status_code=400, detail="The CSV did not contain any recognizable review text columns.")

    active_reviews = reviews
    active_payload = build_dashboard_payload(reviews=reviews, dataset_name=file.filename)
    active_dataset_name = file.filename

    return {
        "fileName": file.filename,
        "payload": active_payload,
    }


def payload_to_report_text(payload: dict[str, object], dataset_name: str) -> str:
    summary = payload.get("summary", {})
    metrics = payload.get("metrics", {})
    top_tags = payload.get("topTags", [])
    source_breakdown = payload.get("sourceBreakdown", [])

    lines: list[str] = []
    lines.append("Text Mining & Sentiment Analysis Report")
    lines.append(f"Generated At: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Dataset: {dataset_name}")
    lines.append("")

    lines.append("Summary")
    lines.append(f"- Total Reviews: {summary.get('reviewCount', 0)}")
    lines.append(f"- Positive: {summary.get('positiveCount', 0)}")
    lines.append(f"- Neutral: {summary.get('neutralCount', 0)}")
    lines.append(f"- Negative: {summary.get('negativeCount', 0)}")
    lines.append(f"- Model Accuracy: {summary.get('modelAccuracy', 0)}")
    lines.append("")

    lines.append("Metrics")
    lines.append(f"- Precision: {metrics.get('precision', 0)}")
    lines.append(f"- Recall: {metrics.get('recall', 0)}")
    lines.append(f"- F1: {metrics.get('f1', 0)}")
    lines.append("")

    lines.append("Top Tags")
    for item in top_tags[:10]:
        lines.append(f"- {item.get('tag', '')}: {item.get('score', 0)}")
    lines.append("")

    lines.append("Source Breakdown")
    for item in source_breakdown:
        source = item.get("source", "unknown")
        total = item.get("total", 0)
        pos = item.get("positive", 0)
        neu = item.get("neutral", 0)
        neg = item.get("negative", 0)
        lines.append(f"- {source}: total={total}, positive={pos}, neutral={neu}, negative={neg}")

    lines.append("")
    lines.append("This text output is PDF-ready and can be pasted into your report or exported via document tools.")
    return "\n".join(lines)


@app.get("/api/export/json")
def export_json() -> dict[str, object]:
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "datasetName": active_dataset_name,
        "payload": active_payload,
    }


@app.get("/api/export/report-text", response_class=PlainTextResponse)
def export_report_text() -> str:
    return payload_to_report_text(active_payload, active_dataset_name)


@app.post("/api/predict", response_model=PredictResponse)
def predict(review: ReviewInput) -> dict[str, object]:
    return predict_review(review.text)


@app.post("/api/analyze")
def analyze(payload: AnalyzeRequest) -> dict[str, object]:
    items = [review.model_dump() for review in payload.reviews]
    if not items:
        return active_payload
    return {"received": len(items), "predictions": [predict_review(item["text"]) for item in items]}
