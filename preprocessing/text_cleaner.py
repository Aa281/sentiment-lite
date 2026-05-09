import re
from typing import Any


def clean_text(text: Any) -> str:
    """面向英文评论/反馈的轻量级清洗函数。"""
    text = "" if text is None else str(text)

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text