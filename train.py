from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Any, cast

import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from config import CONFIG
from datasets.dataset_factory import load_dataset
from features.lexicon_features import extract_lexicon_features
from features.vectorizer import build_vectorizer
from preprocessing.text_cleaner import clean_text


def normalize_binary_label(value: Any) -> int:
    """将不同格式的情感标签统一转换为 0/1。"""
    text = str(value).strip().lower()

    if text in {"1", "positive", "pos", "true", "4"}:
        return 1

    if text in {"0", "negative", "neg", "false"}:
        return 0

    try:
        return 1 if int(float(text)) > 0 else 0
    except (TypeError, ValueError) as exc:
        raise ValueError(f"无法识别标签：{value}") from exc


def save_pickle(obj: Any, path: Path) -> None:
    """保存模型或向量器到本地 pkl 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(obj))


def train_and_save(
    dataset: str,
    max_features: int,
    ngram_range: tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """训练 LogisticRegression 和 ImprovedLR，并保存模型文件。"""
    model_dir = Path(CONFIG["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {dataset}")

    texts, labels = load_dataset(dataset)

    cleaned_texts = texts.astype(str).apply(clean_text)
    binary_labels = labels.apply(normalize_binary_label)

    (
        train_texts,
        test_texts,
        train_labels,
        test_labels,
    ) = train_test_split(
        cleaned_texts,
        binary_labels,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=binary_labels if binary_labels.nunique() == 2 else None,
    )

    print("Building TF-IDF vectorizer...")

    vectorizer = build_vectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
    )

    train_tfidf = vectorizer.fit_transform(train_texts)
    test_tfidf = vectorizer.transform(test_texts)

    result_rows: list[dict[str, Any]] = []

    print("Training LogisticRegression...")

    start_time = time.perf_counter()

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(train_tfidf, train_labels)

    train_time = time.perf_counter() - start_time
    lr_predictions = lr_model.predict(test_tfidf)

    result_rows.append(
        {
            "model": "LogisticRegression",
            "accuracy": accuracy_score(test_labels, lr_predictions),
            "f1": f1_score(test_labels, lr_predictions, zero_division=0),
            "train_time_seconds": train_time,
        }
    )

    print("Training ImprovedLR...")

    train_lexicon = extract_lexicon_features(train_texts, mode="all")
    test_lexicon = extract_lexicon_features(test_texts, mode="all")

    train_fusion = hstack([train_tfidf, train_lexicon])
    test_fusion = hstack([test_tfidf, test_lexicon])

    start_time = time.perf_counter()

    improved_lr_model = LogisticRegression(
        max_iter=2000,
        C=2.0,
        solver="liblinear",
    )

    improved_lr_model.fit(train_fusion, train_labels)

    train_time = time.perf_counter() - start_time
    improved_predictions = improved_lr_model.predict(test_fusion)

    result_rows.append(
        {
            "model": "ImprovedLR",
            "accuracy": accuracy_score(test_labels, improved_predictions),
            "f1": f1_score(test_labels, improved_predictions, zero_division=0),
            "train_time_seconds": train_time,
        }
    )

    save_pickle(lr_model, model_dir / "lr_model.pkl")
    save_pickle(improved_lr_model, model_dir / "improved_lr_model.pkl")
    save_pickle(vectorizer, model_dir / "tfidf_vectorizer.pkl")

    result_df = pd.DataFrame(result_rows)

    result_path = model_dir / "training_metrics.csv"
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")

    print("Models saved to:", model_dir)
    print(result_df)

    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sentiment Lite models")

    parser.add_argument(
        "--dataset",
        default=CONFIG["dataset"],
        choices=["imdb", "sst", "twitter"],
    )

    parser.add_argument(
        "--max-features",
        type=int,
        default=CONFIG["max_features"],
    )

    parser.add_argument(
        "--ngram",
        default="1,2",
        help="例如 1,1 / 1,2 / 2,2",
    )

    args = parser.parse_args()

    ngram_parts = tuple(int(item.strip()) for item in args.ngram.split(","))

    if len(ngram_parts) != 2:
        raise ValueError("--ngram 必须是两个数字，例如 1,2")

    train_and_save(
        dataset=args.dataset,
        max_features=args.max_features,
        ngram_range=cast(tuple[int, int], ngram_parts),
    )


if __name__ == "__main__":
    main()