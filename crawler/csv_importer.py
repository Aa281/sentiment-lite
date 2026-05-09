from __future__ import annotations

from pathlib import Path

import pandas as pd


TEXT_COLUMN_CANDIDATES = [
    "text",
    "comment",
    "content",
    "review",
    "message",
    "feedback",
    "评论",
    "内容",
    "文本",
    "反馈",
]


def detect_text_column(df: pd.DataFrame) -> str:
    """自动识别文本列。"""
    lower_map = {str(col).strip().lower(): col for col in df.columns}

    for candidate in TEXT_COLUMN_CANDIDATES:
        key = candidate.lower()
        if key in lower_map:
            return lower_map[key]

    raise ValueError(
        "未找到文本列。请确保文件中包含以下任意列名："
        + ", ".join(TEXT_COLUMN_CANDIDATES)
    )


def read_table(file_path: str | Path) -> pd.DataFrame:
    """读取 CSV / Excel 文件。"""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError("仅支持 CSV / Excel 文件。")


def import_text_file(file_path: str | Path) -> pd.DataFrame:
    """
    导入外部文件，并统一输出 text 列。
    其他列作为元数据保留。
    """
    df = read_table(file_path)
    text_column = detect_text_column(df)

    result = df.copy()

    if text_column != "text":
        result = result.rename(columns={text_column: "text"})

    result["text"] = result["text"].astype(str)

    return result


def import_folder(folder_path: str | Path) -> pd.DataFrame:
    """
    批量导入文件夹中的 CSV / Excel 文件。
    """
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"文件夹不存在：{folder}")

    files = list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")) + list(folder.glob("*.xls"))

    if not files:
        return pd.DataFrame(columns=["source_file", "text"])

    frames = []

    for file_path in files:
        try:
            df = import_text_file(file_path)
            df.insert(0, "source_file", file_path.name)
            frames.append(df)
        except Exception as exc:
            frames.append(
                pd.DataFrame(
                    [
                        {
                            "source_file": file_path.name,
                            "text": "",
                            "import_error": str(exc),
                        }
                    ]
                )
            )

    return pd.concat(frames, ignore_index=True)