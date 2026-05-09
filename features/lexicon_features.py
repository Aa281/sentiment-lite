from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


POSITIVE_WORDS = {
    "good",
    "great",
    "excellent",
    "amazing",
    "wonderful",
    "love",
    "best",
    "happy",
    "nice",
    "positive",
    "awesome",
    "fantastic",
    "brilliant",
    "enjoy",
    "liked",
    "perfect",
    "recommend",
    "satisfied",
    "helpful",
}


NEGATIVE_WORDS = {
    "bad",
    "terrible",
    "awful",
    "worst",
    "hate",
    "poor",
    "sad",
    "negative",
    "boring",
    "disappointing",
    "horrible",
    "ugly",
    "annoying",
    "waste",
    "failed",
    "delay",
    "late",
    "broken",
    "refund",
    "angry",
    "complaint",
}


NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "none",
    "hardly",
    "scarcely",
    "n't",
}


DEGREE_WORDS = {
    "very",
    "extremely",
    "too",
    "really",
    "so",
    "quite",
    "highly",
    "deeply",
    "strongly",
}


def extract_lexicon_features(texts, mode: str = "all") -> csr_matrix:
    """
    提取轻量情感统计特征。

    mode:
    - sentiment_only: 正负情感词数量
    - sentiment_negation: 情感词 + 否定词
    - basic: 情感词 + 否定词 + 程度副词
    - all: 上述特征 + 长度等基础统计特征
    """
    rows = []

    for text in texts:
        text = "" if text is None else str(text)
        words = text.split()

        pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)
        negation_count = sum(1 for w in words if w in NEGATION_WORDS)
        degree_count = sum(1 for w in words if w in DEGREE_WORDS)

        text_length = len(words)
        avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0

        positive_ratio = pos_count / text_length if text_length else 0.0
        negative_ratio = neg_count / text_length if text_length else 0.0

        if mode == "sentiment_only":
            row = [
                pos_count,
                neg_count,
            ]

        elif mode == "sentiment_negation":
            row = [
                pos_count,
                neg_count,
                negation_count,
            ]

        elif mode == "basic":
            row = [
                pos_count,
                neg_count,
                negation_count,
                degree_count,
            ]

        else:
            row = [
                pos_count,
                neg_count,
                negation_count,
                degree_count,
                text_length,
                avg_word_len,
                positive_ratio,
                negative_ratio,
            ]

        rows.append(row)

    return csr_matrix(np.asarray(rows, dtype=float))