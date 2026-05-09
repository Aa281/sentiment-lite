from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd


HIGH_RISK_THRESHOLD = 0.85
MEDIUM_RISK_THRESHOLD = 0.65


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if pd.isna(value):
            return default

        return float(value)

    except (TypeError, ValueError):
        return default


def normalize_label(label: Any) -> str:
    text = str(label).strip().lower()

    if text in {"1", "positive", "pos", "true"}:
        return "Positive"

    if text in {"0", "negative", "neg", "false"}:
        return "Negative"

    return str(label)


def assess_risk(label: Any, confidence: Optional[float]) -> str:
    label = normalize_label(label)
    conf = safe_float(confidence, 0.0) or 0.0

    if label == "Negative" and conf >= HIGH_RISK_THRESHOLD:
        return "高风险"

    if label == "Negative" and conf >= MEDIUM_RISK_THRESHOLD:
        return "中风险"

    return "低风险"


def build_suggestion(label: Any, confidence: Optional[float]) -> str:
    label = normalize_label(label)
    conf = safe_float(confidence, 0.0) or 0.0

    if label == "Negative" and conf >= HIGH_RISK_THRESHOLD:
        return "建议优先处理：该文本被识别为高置信度负面反馈。"

    if label == "Negative" and conf >= MEDIUM_RISK_THRESHOLD:
        return "建议关注：该文本存在较明显负面倾向。"

    if label == "Negative":
        return "可人工复核：模型识别为负面，但置信度相对较低。"

    if label == "Positive" and conf >= HIGH_RISK_THRESHOLD:
        return "正向反馈：可作为用户满意案例沉淀。"

    return "普通反馈：暂不需要优先处理。"


def add_business_fields(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if "label" in result.columns:
        result["label"] = result["label"].apply(normalize_label)

    if "confidence" not in result.columns:
        result["confidence"] = None

    if "pos_prob" in result.columns:
        result["negative_probability"] = result["pos_prob"].apply(
            lambda x: None if pd.isna(x) else round(1 - float(x), 4)
        )

    result["risk_level"] = result.apply(
        lambda r: assess_risk(r.get("label"), r.get("confidence")),
        axis=1,
    )

    result["suggestion"] = result.apply(
        lambda r: build_suggestion(r.get("label"), r.get("confidence")),
        axis=1,
    )

    if "status" not in result.columns:
        result["status"] = "未处理"

    return result


def filter_negative_feedback(df: pd.DataFrame, risk_level: str = "全部") -> pd.DataFrame:
    if df is None or df.empty or "label" not in df.columns:
        return pd.DataFrame()

    result = df[df["label"].apply(normalize_label) == "Negative"].copy()

    if risk_level != "全部" and "risk_level" in result.columns:
        result = result[result["risk_level"] == risk_level]

    if "confidence" in result.columns:
        result = result.sort_values(
            "confidence",
            ascending=False,
            na_position="last",
        )

    return result


def calculate_dashboard_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "total": 0,
            "positive": 0,
            "negative": 0,
            "negative_ratio": 0.0,
            "high_risk": 0,
            "medium_risk": 0,
            "avg_confidence": None,
            "avg_latency": None,
        }

    total = int(len(df))

    positive = 0
    negative = 0
    if "label" in df.columns:
        label_list = df["label"].apply(normalize_label).tolist()
        positive = label_list.count("Positive")
        negative = label_list.count("Negative")

    high_risk = 0
    medium_risk = 0
    if "risk_level" in df.columns:
        risk_list = df["risk_level"].astype(str).tolist()
        high_risk = risk_list.count("高风险")
        medium_risk = risk_list.count("中风险")

    avg_confidence = None
    if "confidence" in df.columns:
        confidence_series = pd.to_numeric(
            df["confidence"],
            errors="coerce",
        ).dropna()

        if len(confidence_series) > 0:
            avg_confidence = float(confidence_series.mean())

    avg_latency = None
    if "latency_ms" in df.columns:
        latency_series = pd.to_numeric(
            df["latency_ms"],
            errors="coerce",
        ).dropna()

        if len(latency_series) > 0:
            avg_latency = float(latency_series.mean())

    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "negative_ratio": negative / total if total else 0.0,
        "high_risk": high_risk,
        "medium_risk": medium_risk,
        "avg_confidence": avg_confidence,
        "avg_latency": avg_latency,
    }