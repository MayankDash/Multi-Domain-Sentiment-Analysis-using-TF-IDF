from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

IMDB_ROOT = RAW_DATA_DIR / "imdb" / "aclImdb"
AMAZON_CSV = RAW_DATA_DIR / "amazon" / "archive (1)" / "Reviews.csv"
TWITTER_CSV = RAW_DATA_DIR / "twitter" / "training.1600000.processed.noemoticon.csv"


@dataclass
class DatasetLoadResult:
    name: str
    dataframe: pd.DataFrame


def _read_text_files(folder: Path, label: str, source: str, limit: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    count = 0
    for file_path in sorted(folder.glob("*.txt")):
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not text:
            continue

        rows.append({"text": text, "sentiment": label, "source": source})
        count += 1
        if count >= limit:
            break
    return rows


def load_imdb(max_per_label: int = 8000) -> DatasetLoadResult:
    train_pos = IMDB_ROOT / "train" / "pos"
    train_neg = IMDB_ROOT / "train" / "neg"
    test_pos = IMDB_ROOT / "test" / "pos"
    test_neg = IMDB_ROOT / "test" / "neg"

    if not IMDB_ROOT.exists():
        raise FileNotFoundError(f"IMDB folder not found at {IMDB_ROOT}")

    half = max(1, max_per_label // 2)
    rows: list[dict[str, str]] = []
    rows.extend(_read_text_files(train_pos, "positive", "imdb", half))
    rows.extend(_read_text_files(test_pos, "positive", "imdb", max_per_label - half))
    rows.extend(_read_text_files(train_neg, "negative", "imdb", half))
    rows.extend(_read_text_files(test_neg, "negative", "imdb", max_per_label - half))
    dataframe = pd.DataFrame(rows)
    return DatasetLoadResult(name="imdb", dataframe=dataframe)


def _map_amazon_sentiment(score: float) -> str:
    if score >= 4:
        return "positive"
    if score <= 2:
        return "negative"
    return "neutral"


def load_amazon(sample_size: int = 25000) -> DatasetLoadResult:
    if not AMAZON_CSV.exists():
        raise FileNotFoundError(f"Amazon CSV not found at {AMAZON_CSV}")

    dataframe = pd.read_csv(AMAZON_CSV, usecols=["Text", "Score"], low_memory=False)
    dataframe = dataframe.rename(columns={"Text": "text", "Score": "score"})
    dataframe = dataframe.dropna(subset=["text", "score"])

    if len(dataframe) > sample_size:
        dataframe = dataframe.sample(sample_size, random_state=42)

    dataframe["sentiment"] = dataframe["score"].apply(_map_amazon_sentiment)
    dataframe["source"] = "amazon"
    return DatasetLoadResult(name="amazon", dataframe=dataframe[["text", "sentiment", "source"]].reset_index(drop=True))


def _map_twitter_sentiment(target: int) -> str:
    if int(target) == 4:
        return "positive"
    return "negative"


def load_twitter(sample_size: int = 25000, read_rows: int = 400000) -> DatasetLoadResult:
    if not TWITTER_CSV.exists():
        raise FileNotFoundError(f"Twitter CSV not found at {TWITTER_CSV}")

    columns = ["target", "id", "date", "query", "user", "text"]
    dataframe = pd.read_csv(
        TWITTER_CSV,
        encoding="latin-1",
        names=columns,
        header=None,
        usecols=["target", "text"],
        nrows=read_rows,
    )
    dataframe = dataframe.dropna(subset=["text", "target"])

    if len(dataframe) > sample_size:
        dataframe = dataframe.sample(sample_size, random_state=42)

    dataframe["sentiment"] = dataframe["target"].apply(_map_twitter_sentiment)
    dataframe["source"] = "twitter"
    return DatasetLoadResult(name="twitter", dataframe=dataframe[["text", "sentiment", "source"]].reset_index(drop=True))


def normalize_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized["text"] = normalized["text"].astype(str).str.strip()
    normalized["sentiment"] = normalized["sentiment"].astype(str).str.lower().str.strip()
    normalized["source"] = normalized["source"].astype(str).str.lower().str.strip()
    normalized = normalized[normalized["text"] != ""]
    normalized = normalized[normalized["sentiment"].isin(["positive", "neutral", "negative"])]
    normalized = normalized.drop_duplicates(subset=["text", "source", "sentiment"])
    return normalized.reset_index(drop=True)


def build_merged_dataset(imdb_per_label: int = 7000, amazon_size: int = 18000, twitter_size: int = 18000) -> pd.DataFrame:
    frames: list[pd.DataFrame] = [
        load_imdb(max_per_label=imdb_per_label).dataframe,
        load_amazon(sample_size=amazon_size).dataframe,
        load_twitter(sample_size=twitter_size).dataframe,
    ]
    merged = pd.concat(frames, ignore_index=True)
    merged = normalize_dataframe(merged)
    return merged


def dataset_quality_report(frame: pd.DataFrame) -> dict[str, object]:
    if frame.empty:
        return {
            "rowCount": 0,
            "missingTextCount": 0,
            "duplicateCount": 0,
            "avgTextLength": 0,
            "sentimentDistribution": {},
            "sourceDistribution": {},
        }

    text_lengths = frame["text"].astype(str).str.len()
    duplicates = frame.duplicated(subset=["text", "source", "sentiment"]).sum()

    return {
        "rowCount": int(len(frame)),
        "missingTextCount": int((frame["text"].astype(str).str.strip() == "").sum()),
        "duplicateCount": int(duplicates),
        "avgTextLength": round(float(text_lengths.mean()), 2),
        "minTextLength": int(text_lengths.min()),
        "maxTextLength": int(text_lengths.max()),
        "sentimentDistribution": {key: int(value) for key, value in frame["sentiment"].value_counts().to_dict().items()},
        "sourceDistribution": {key: int(value) for key, value in frame["source"].value_counts().to_dict().items()},
    }


def save_processed_dataset(frame: pd.DataFrame, file_name: str = "merged_reviews.csv") -> Path:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / file_name
    frame.to_csv(output_path, index=False)
    return output_path
