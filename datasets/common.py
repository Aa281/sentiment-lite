from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd

from config import CONFIG


def read_dataset_csv(filename: str) -> pd.DataFrame:
    path = Path(CONFIG["data_dir"]) / filename

    if not path.exists():
        raise FileNotFoundError(
            f"未找到数据文件：{path}\n"
            "请先将转换后的数据 CSV 放入 data/ 目录，或运行 scripts/ 下的数据转换脚本。"
        )

    return pd.read_csv(path)


def pick_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
    fallback_index: int | None = None,
) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col]

    if fallback_index is not None and len(df.columns) > fallback_index:
        return df.iloc[:, fallback_index]

    raise ValueError(f"未找到可用列。当前列：{list(df.columns)}")


def load_text_label_csv(
    filename: str,
    text_candidates,
    label_candidates,
) -> Tuple[pd.Series, pd.Series]:
    df = read_dataset_csv(filename)

    texts = pick_column(df, text_candidates, fallback_index=0)
    labels = pick_column(df, label_candidates, fallback_index=1)

    return texts, labels