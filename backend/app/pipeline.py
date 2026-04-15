from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import re
from typing import Iterable

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "his",
    "i",
    "in",
    "is",
    "it",
    "its",
    "my",
    "of",
    "on",
    "or",
    "our",
    "so",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "with",
    "you",
    "your",
}


POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "brilliant",
    "clean",
    "excellent",
    "fast",
    "great",
    "helpful",
    "impressive",
    "love",
    "perfect",
    "reliable",
    "smooth",
    "stunning",
    "useful",
}


NEGATIVE_WORDS = {
    "awkward",
    "bad",
    "buggy",
    "confusing",
    "delay",
    "expensive",
    "hard",
    "lag",
    "messy",
    "poor",
    "slow",
    "terrible",
    "unhelpful",
    "weak",
    "worst",
}


VALID_SENTIMENTS = {"positive", "neutral", "negative"}


@dataclass
class TrainedModel:
    pipeline: Pipeline
    labels: list[str]


ACTIVE_MODEL: TrainedModel | None = None


SAMPLE_REVIEWS = [
    {"text": "The event registration was smooth and the speakers were excellent.", "source": "event", "sentiment": "positive"},
    {"text": "The photo quality was decent, but the editing tools felt limited.", "source": "photo", "sentiment": "neutral"},
    {"text": "The video buffering was terrible and the playback kept freezing.", "source": "video", "sentiment": "negative"},
    {"text": "I loved the clean interface and the fast response time.", "source": "product", "sentiment": "positive"},
    {"text": "The content was okay, nothing special but not frustrating either.", "source": "event", "sentiment": "neutral"},
    {"text": "The product broke after one day and support was unhelpful.", "source": "product", "sentiment": "negative"},
    {"text": "Great design, great colors, and the experience feels premium.", "source": "photo", "sentiment": "positive"},
    {"text": "The interface is confusing and the workflow is hard to follow.", "source": "product", "sentiment": "negative"},
    {"text": "The live session was informative and the hosts handled questions well.", "source": "event", "sentiment": "positive"},
    {"text": "The clip was fine, but the audio balance could be improved.", "source": "video", "sentiment": "neutral"},
    {"text": "The delivery was fast and the build quality is impressive.", "source": "product", "sentiment": "positive"},
    {"text": "The demo felt cluttered, slow, and visually noisy.", "source": "event", "sentiment": "negative"},
    {"text": "The photo composition looked strong but the shadows needed work.", "source": "photo", "sentiment": "neutral"},
    {"text": "I would absolutely recommend this because the experience was excellent.", "source": "product", "sentiment": "positive"},
    {"text": "The update introduced bugs and the app became very slow.", "source": "video", "sentiment": "negative"},
]


def clean_text(text: str) -> str:
    lowered = text.lower()
    stripped = re.sub(r"http\S+|www\S+|[^a-z\s]", " ", lowered)
    return re.sub(r"\s+", " ", stripped).strip()


def tokenize(text: str) -> list[str]:
    return [token for token in clean_text(text).split() if token not in STOPWORDS and len(token) > 2]


def simple_sentiment_score(tokens: Iterable[str]) -> float:
    tokens = list(tokens)
    if not tokens:
        return 0.0

    positive_hits = sum(1 for token in tokens if token in POSITIVE_WORDS)
    negative_hits = sum(1 for token in tokens if token in NEGATIVE_WORDS)
    return (positive_hits - negative_hits) / max(len(tokens), 1)


def label_from_score(score: float) -> str:
    if score >= 0.06:
        return "positive"
    if score <= -0.04:
        return "negative"
    return "neutral"


def extract_tags(texts: list[str], top_n: int = 12) -> list[dict[str, float]]:
    if not texts:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    scores = matrix.sum(axis=0).A1
    features = vectorizer.get_feature_names_out()
    ranked = sorted(zip(features, scores), key=lambda item: item[1], reverse=True)
    return [{"tag": tag, "score": round(float(score), 3)} for tag, score in ranked[:top_n]]


def extract_bow_terms(texts: list[str], top_n: int = 12) -> list[dict[str, int]]:
    if not texts:
        return []

    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 1), min_df=2)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return []

    counts = matrix.sum(axis=0).A1
    features = vectorizer.get_feature_names_out()
    ranked = sorted(zip(features, counts), key=lambda item: item[1], reverse=True)
    return [{"term": term, "count": int(count)} for term, count in ranked[:top_n]]


def build_model(texts: list[str], labels: list[str]):
    if not texts or len(set(labels)) < 2:
        return {
            "classifier": None,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "report": "Not enough labeled samples to train a classification model.",
        }

    class_counts = Counter(labels)
    if min(class_counts.values()) < 2 or len(texts) < 4:
        majority = class_counts.most_common(1)[0][0]
        return {
            "classifier": None,
            "accuracy": round(float(class_counts[majority] / len(labels)), 3),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "report": "Dataset too small for a reliable train/test split. Displaying baseline statistics only.",
        }

    pipeline = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="weighted", zero_division=0)

    return {
        "classifier": TrainedModel(pipeline=pipeline, labels=sorted(set(labels))),
        "accuracy": round(float(accuracy), 3),
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1": round(float(f1), 3),
        "report": classification_report(y_test, predictions, zero_division=0),
    }


def enrich_reviews(reviews: list[dict[str, str]]) -> list[dict[str, object]]:
    enriched = []
    for review in reviews:
        tokens = tokenize(review["text"])
        score = simple_sentiment_score(tokens)
        provided_sentiment = coerce_sentiment(review.get("sentiment"))
        sentiment = provided_sentiment or label_from_score(score)
        enriched.append(
            {
                **review,
                "clean_text": " ".join(tokens),
                "sentiment": sentiment,
                "confidence": round(min(0.98, 0.6 + abs(score) * 3), 3),
                "tags": [token for token in tokens if token not in STOPWORDS][:5],
            }
        )
    return enriched


def coerce_sentiment(value: object) -> str | None:
    if value is None:
        return None

    text = str(value).strip().lower()
    if not text:
        return None

    mapping = {
        "positive": "positive",
        "pos": "positive",
        "1": "positive",
        "4": "positive",
        "5": "positive",
        "neutral": "neutral",
        "neu": "neutral",
        "0": "neutral",
        "3": "neutral",
        "negative": "negative",
        "neg": "negative",
        "-1": "negative",
        "2": "negative",
    }
    sentiment = mapping.get(text)
    if sentiment in VALID_SENTIMENTS:
        return sentiment
    return None


def extract_review_text(row: dict[str, object]) -> str:
    for key in ("text", "review", "comment", "feedback", "content", "message"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def extract_row_sentiment(row: dict[str, object]) -> str | None:
    for key in ("sentiment", "label", "polarity", "score", "rating", "stars", "target"):
        if key in row:
            sentiment = coerce_sentiment(row.get(key))
            if sentiment:
                return sentiment
    return None


def normalize_uploaded_reviews(rows: list[dict[str, object]], fallback_source: str = "upload") -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        text = extract_review_text(row)
        if not text:
            continue

        sentiment = extract_row_sentiment(row)
        if not sentiment:
            sentiment = label_from_score(simple_sentiment_score(tokenize(text)))

        source = str(row.get("source") or fallback_source).strip() or fallback_source
        normalized.append(
            {
                "text": text,
                "source": source,
                "sentiment": sentiment,
            }
        )
    return normalized


def parse_csv_reviews(content: bytes) -> list[dict[str, str]]:
    dataframe = pd.read_csv(BytesIO(content))
    rows = dataframe.to_dict(orient="records")
    return normalize_uploaded_reviews(rows)


def build_dashboard_payload(
    reviews: list[dict[str, str]] | None = None,
    dataset_name: str = "sample dataset",
) -> dict[str, object]:
    global ACTIVE_MODEL

    source_reviews = reviews or SAMPLE_REVIEWS
    enriched = enrich_reviews(source_reviews)
    labeled_rows = [review for review in enriched if review["clean_text"]]
    labels = [review["sentiment"] for review in labeled_rows]
    texts = [review["clean_text"] for review in labeled_rows]
    model = build_model(texts, labels)
    ACTIVE_MODEL = model["classifier"]
    sentiment_counts = Counter(labels)
    source_counts = Counter(review["source"] for review in enriched)
    source_sentiment = {
        source: Counter(review["sentiment"] for review in enriched if review["source"] == source)
        for source in source_counts
    }
    tags = extract_tags(texts)
    bow_terms = extract_bow_terms(texts)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts) if texts else None
    reduced_dimensions: list[list[float]] = []
    if matrix is not None and matrix.shape[0] > 1 and matrix.shape[1] > 1:
        n_components = min(2, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if n_components >= 1:
            reduced_dimensions = TruncatedSVD(n_components=n_components, random_state=42).fit_transform(matrix).tolist()

    review_cards = []
    for index, review in enumerate(enriched[:8]):
        review_cards.append(
            {
                "id": index + 1,
                "text": review["text"],
                "source": review["source"],
                "sentiment": review["sentiment"],
                "confidence": review["confidence"],
                "tags": review["tags"],
            }
        )

    return {
        "summary": {
            "reviewCount": len(enriched),
            "positiveCount": sentiment_counts["positive"],
            "neutralCount": sentiment_counts["neutral"],
            "negativeCount": sentiment_counts["negative"],
            "modelAccuracy": model["accuracy"],
            "tagCount": len(tags),
            "bowCount": len(bow_terms),
            "datasetName": dataset_name,
        },
        "metrics": {"precision": model["precision"], "recall": model["recall"], "f1": model["f1"]},
        "sentimentBreakdown": [
            {"label": label, "value": sentiment_counts[label], "share": round(sentiment_counts[label] / len(enriched) * 100, 1)}
            for label in ["positive", "neutral", "negative"]
        ],
        "sourceBreakdown": [
            {
                "source": source,
                "total": source_counts[source],
                "positive": source_sentiment[source]["positive"],
                "neutral": source_sentiment[source]["neutral"],
                "negative": source_sentiment[source]["negative"],
            }
            for source in sorted(source_counts)
        ],
        "topTags": tags,
        "bowTerms": bow_terms,
        "reviewCards": review_cards,
        "dimensionalityReduction": {
            "method": "TruncatedSVD",
            "points": [
                {
                    "x": round(float(point[0]), 3),
                    "y": round(float(point[1]) if len(point) > 1 else 0.0, 3),
                    "label": label,
                }
                for point, label in zip(reduced_dimensions, labels)
            ],
        },
        "pipelineStages": [
            {"name": "Collect", "detail": "Load event, photo, video, and product reviews."},
            {"name": "Clean", "detail": "Normalize casing, punctuation, and stopwords."},
            {"name": "Vectorize", "detail": "Build BoW and TF-IDF representations."},
            {"name": "Reduce", "detail": "Compress high-dimensional TF-IDF features with SVD."},
            {"name": "Classify", "detail": "Predict positive, neutral, or negative sentiment."},
            {"name": "Tag", "detail": "Rank keywords and enrich review labels."},
        ],
        "modelReport": model["report"],
    }


def predict_review(text: str) -> dict[str, object]:
    tokens = tokenize(text)
    cleaned = " ".join(tokens)
    tags = [token for token in tokens if token not in STOPWORDS][:5]

    if ACTIVE_MODEL is not None and cleaned:
        prediction = ACTIVE_MODEL.pipeline.predict([cleaned])[0]
        confidence = 0.7
        if hasattr(ACTIVE_MODEL.pipeline, "predict_proba"):
            probabilities = ACTIVE_MODEL.pipeline.predict_proba([cleaned])[0]
            confidence = float(max(probabilities))
        return {
            "sentiment": str(prediction),
            "confidence": round(confidence, 3),
            "tags": tags,
        }

    score = simple_sentiment_score(tokens)
    return {
        "sentiment": label_from_score(score),
        "confidence": round(min(0.98, 0.6 + abs(score) * 3), 3),
        "tags": tags,
    }
