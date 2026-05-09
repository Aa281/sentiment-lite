from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from business.risk_analyzer import calculate_dashboard_metrics, filter_negative_feedback
from config import CONFIG


REPORT_DIR = Path(CONFIG["report_dir"])


def ensure_report_dir() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _fmt_float(value, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def generate_markdown_report(
    df: pd.DataFrame,
    title: str = "Sentiment Lite 情感分析报告",
) -> str:
    metrics = calculate_dashboard_metrics(df)
    negative_df = filter_negative_feedback(df).head(10)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"# {title}",
        "",
        f"生成时间：{now}",
        "",
        "## 1. 核心指标",
        "",
        f"- 分析文本总数：{metrics['total']}",
        f"- 正面文本数量：{metrics['positive']}",
        f"- 负面文本数量：{metrics['negative']}",
        f"- 负面占比：{metrics['negative_ratio']:.2%}",
        f"- 高风险负面数量：{metrics['high_risk']}",
        f"- 中风险负面数量：{metrics['medium_risk']}",
        f"- 平均置信度：{_fmt_float(metrics['avg_confidence'])}",
        f"- 平均推理耗时：{_fmt_float(metrics['avg_latency'])} ms",
        "",
        "## 2. 业务判断",
        "",
    ]

    if metrics["high_risk"] > 0:
        lines.append("存在高风险负面反馈，建议优先安排客服或运营人员处理。")
    elif metrics["negative"] > 0:
        lines.append("存在一定数量的负面反馈，建议结合业务场景进行人工复核。")
    elif metrics["total"] > 0:
        lines.append("本批次暂未发现明显负面反馈，整体情绪表现较好。")
    else:
        lines.append("暂无可分析数据。")

    lines += [
        "",
        "## 3. 重点负面反馈 Top 10",
        "",
    ]

    if negative_df.empty:
        lines.append("暂无负面反馈。")
    else:
        for idx, row in enumerate(negative_df.itertuples(index=False), start=1):
            text = getattr(row, "original_text", "") or getattr(row, "text", "")
            confidence = getattr(row, "confidence", None)
            risk_level = getattr(row, "risk_level", "")
            suggestion = getattr(row, "suggestion", "")

            lines.extend(
                [
                    f"### {idx}. {risk_level} / 置信度：{_fmt_float(confidence)}",
                    "",
                    f"> {str(text).replace(chr(10), ' ')}",
                    "",
                    f"处理建议：{suggestion}",
                    "",
                ]
            )

    return "\n".join(lines)


def save_markdown_report(df: pd.DataFrame, filename: Optional[str] = None) -> Path:
    ensure_report_dir()

    if filename is None:
        filename = f"sentiment_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

    path = REPORT_DIR / filename

    path.write_text(generate_markdown_report(df), encoding="utf-8")

    return path