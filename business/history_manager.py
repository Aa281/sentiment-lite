from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config import CONFIG


HISTORY_DIR = Path(CONFIG["history_dir"])
HISTORY_FILE = HISTORY_DIR / "prediction_history.csv"


HISTORY_COLUMNS = [
    "batch_id",
    "created_at",
    "source",
    "original_text",
    "cleaned_text",
    "label",
    "confidence",
    "pos_prob",
    "negative_probability",
    "latency_ms",
    "risk_level",
    "suggestion",
    "status",
]


def ensure_history_dir() -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_history(limit: Optional[int] = None) -> pd.DataFrame:
    ensure_history_dir()

    if not HISTORY_FILE.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    df = pd.read_csv(HISTORY_FILE)

    for col in HISTORY_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df = df[HISTORY_COLUMNS]

    if limit is not None and limit > 0:
        return df.tail(limit).reset_index(drop=True)

    return df


def append_history(df: pd.DataFrame, source: str = "manual") -> pd.DataFrame:
    ensure_history_dir()

    if df is None or df.empty:
        return load_history()

    records = df.copy()

    if "original_text" not in records.columns:
        records["original_text"] = records.get("text", "")

    if "cleaned_text" not in records.columns:
        records["cleaned_text"] = records.get("text", "")

    batch_id = datetime.now().strftime("%Y%m%d%H%M%S")

    records["batch_id"] = batch_id
    records["created_at"] = now_str()
    records["source"] = source

    for col in HISTORY_COLUMNS:
        if col not in records.columns:
            records[col] = None

    records = records[HISTORY_COLUMNS]

    old = load_history()
    combined = pd.concat([old, records], ignore_index=True)

    combined.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")

    return combined


def clear_history() -> None:
    ensure_history_dir()

    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()