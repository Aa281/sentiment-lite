from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.sparse import hstack

from config import CONFIG
from features.lexicon_features import extract_lexicon_features
from preprocessing.text_cleaner import clean_text


MODEL_DIR = Path(CONFIG["model_dir"])


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as file:
        return pickle.load(file)


def normalize_label(label: Any) -> str:
    text = str(label).strip().lower()

    if text in {"1", "positive", "pos", "true"}:
        return "Positive"

    if text in {"0", "negative", "neg", "false"}:
        return "Negative"

    return str(label)


class SentimentPredictor:
    """加载本地轻量模型并提供单条/批量预测。"""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir or MODEL_DIR)

        self.vectorizer_path = self.model_dir / "tfidf_vectorizer.pkl"
        self.lr_model_path = self.model_dir / "lr_model.pkl"
        self.improved_lr_model_path = self.model_dir / "improved_lr_model.pkl"

        missing_files = [
            str(model_path)
            for model_path in [
                self.vectorizer_path,
                self.lr_model_path,
                self.improved_lr_model_path,
            ]
            if not model_path.exists()
        ]

        if missing_files:
            raise FileNotFoundError(
                "缺少模型文件：\n"
                + "\n".join(missing_files)
                + "\n请先运行 python train.py 训练并保存模型。"
            )

        self.vectorizer: Any = load_pickle(self.vectorizer_path)
        self.lr_model: Any = load_pickle(self.lr_model_path)
        self.improved_lr_model: Any = load_pickle(self.improved_lr_model_path)

    def _get_model_and_features(
        self,
        texts: Iterable[str],
        model_name: str = "ImprovedLR",
    ) -> tuple[list[str], list[str], Any, Any]:
        original_texts = ["" if text is None else str(text) for text in texts]
        cleaned_texts = [clean_text(text) for text in original_texts]

        x_tfidf = self.vectorizer.transform(cleaned_texts)

        if model_name == "LogisticRegression":
            return original_texts, cleaned_texts, self.lr_model, x_tfidf

        if model_name == "ImprovedLR":
            x_lexicon = extract_lexicon_features(cleaned_texts, mode="all")
            x_fusion = hstack([x_tfidf, x_lexicon])

            return original_texts, cleaned_texts, self.improved_lr_model, x_fusion

        raise ValueError("Unsupported model_name. Choose from: ImprovedLR / LogisticRegression")

    @staticmethod
    def _probabilities_and_confidence(model: Any, x_input: Any) -> tuple[list[Any], list[Any]]:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(x_input)

            if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
                classes = list(model.classes_)

                if 1 in classes:
                    positive_index = classes.index(1)
                elif "1" in classes:
                    positive_index = classes.index("1")
                else:
                    positive_index = 1

                positive_probabilities = probabilities[:, positive_index]
                confidences = np.max(probabilities, axis=1)

                return positive_probabilities.tolist(), confidences.tolist()

            values = np.max(probabilities, axis=1)

            return values.tolist(), values.tolist()

        if hasattr(model, "decision_function"):
            scores = model.decision_function(x_input)

            if len(scores.shape) == 1:
                positive_probabilities = 1 / (1 + np.exp(-scores))
                confidences = np.maximum(
                    positive_probabilities,
                    1 - positive_probabilities,
                )

                return positive_probabilities.tolist(), confidences.tolist()

        sample_count = x_input.shape[0]

        return [None] * sample_count, [None] * sample_count

    def predict_single(
        self,
        text: str,
        model_name: str = "ImprovedLR",
    ) -> dict[str, Any]:
        return self.predict_batch([text], model_name=model_name)[0]

    def predict_batch(
        self,
        texts: Iterable[str],
        model_name: str = "ImprovedLR",
    ) -> list[dict[str, Any]]:
        original_texts, cleaned_texts, model, x_input = self._get_model_and_features(
            texts,
            model_name=model_name,
        )

        start_time = time.perf_counter()

        predictions = model.predict(x_input)
        positive_probabilities, confidences = self._probabilities_and_confidence(
            model,
            x_input,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000
        avg_latency_ms = latency_ms / len(cleaned_texts) if cleaned_texts else 0.0

        rows: list[dict[str, Any]] = []

        for original_text, cleaned_text, prediction, positive_probability, confidence in zip(
            original_texts,
            cleaned_texts,
            predictions,
            positive_probabilities,
            confidences,
        ):
            label = normalize_label(prediction)

            rows.append(
                {
                    "original_text": original_text,
                    "cleaned_text": cleaned_text,
                    "label": label,
                    "confidence": (
                        round(float(confidence), 4)
                        if confidence is not None
                        else None
                    ),
                    "pos_prob": (
                        round(float(positive_probability), 4)
                        if positive_probability is not None
                        else None
                    ),
                    "latency_ms": round(float(avg_latency_ms), 4),
                }
            )

        return rows

    def predict_batch_with_labels(
        self,
        texts: Iterable[str],
        true_labels: Iterable[Any],
        model_name: str = "ImprovedLR",
    ) -> pd.DataFrame:
        label_list = list(true_labels)
        results = self.predict_batch(texts, model_name=model_name)

        if len(results) != len(label_list):
            raise ValueError("texts 与 true_labels 长度不一致。")

        for row, true_label in zip(results, label_list):
            row["true_label"] = normalize_label(true_label)
            row["pred_label"] = row["label"]
            row["is_correct"] = row["true_label"] == row["pred_label"]

            if row["pos_prob"] is not None:
                row["neg_prob"] = round(1 - float(row["pos_prob"]), 4)
            else:
                row["neg_prob"] = None

        return pd.DataFrame(results)