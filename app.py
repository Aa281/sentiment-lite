from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from business.history_manager import append_history, clear_history, load_history
from business.report_generator import generate_markdown_report, save_markdown_report
from business.risk_analyzer import (
    add_business_fields,
    calculate_dashboard_metrics,
    filter_negative_feedback,
)
from config import CONFIG
from utils.predictor import SentimentPredictor


st.set_page_config(
    page_title="Sentiment Lite 智能评论情感分析平台",
    page_icon="💬",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* 主展示区宽度与边距 */
    .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    /* 整体字体缩小 */
    html, body, [class*="css"] {
        font-size: 14px;
    }

    /* 标题缩小 */
    h1 {
        font-size: 1.8rem !important;
    }

    h2 {
        font-size: 1.45rem !important;
    }

    h3 {
        font-size: 1.15rem !important;
    }

    /* Markdown 文本缩小 */
    [data-testid="stMarkdownContainer"] {
        font-size: 0.92rem;
        line-height: 1.6;
    }

    /* 表格字体缩小 */
    [data-testid="stDataFrame"] {
        font-size: 0.85rem;
    }

    /* 长文本自动换行 */
    div, p, span {
        word-break: break-word;
        overflow-wrap: anywhere;
    }

    /* 侧边栏稍微缩小 */
    [data-testid="stSidebar"] {
        min-width: 240px;
        max-width: 280px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_predictor() -> SentimentPredictor:
    return SentimentPredictor()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")

def get_column_series(df: pd.DataFrame, column_name: str) -> pd.Series:
    """
    安全获取 DataFrame 中的一列。
    如果因为拼接导致出现重复列名，则默认取最后一列。
    批量预测中最后一列通常是模型预测结果。
    """
    column_data = df.loc[:, column_name]

    if isinstance(column_data, pd.DataFrame):
        return column_data.iloc[:, -1]

    return column_data

def read_uploaded_table(file_obj) -> pd.DataFrame:
    file_name = file_obj.name.lower()

    if file_name.endswith(".csv"):
        return pd.read_csv(file_obj)

    if file_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_obj)

    raise ValueError("仅支持 CSV / Excel 文件。")



def get_latest_results() -> pd.DataFrame:
    return st.session_state.get("latest_results", pd.DataFrame())


def save_latest_results(df: pd.DataFrame) -> None:
    st.session_state["latest_results"] = df.copy()


def show_dashboard_metrics(df: pd.DataFrame) -> None:
    metrics = calculate_dashboard_metrics(df)

    col_total, col_pos, col_neg, col_ratio = st.columns(4)
    col_total.metric("分析文本总数", metrics["total"])
    col_pos.metric("正面数量", metrics["positive"])
    col_neg.metric("负面数量", metrics["negative"])
    col_ratio.metric("负面占比", f"{metrics['negative_ratio']:.2%}")

    col_high, col_medium, col_conf, col_latency = st.columns(4)
    col_high.metric("高风险负面", metrics["high_risk"])
    col_medium.metric("中风险负面", metrics["medium_risk"])
    col_conf.metric(
        "平均置信度",
        "N/A" if metrics["avg_confidence"] is None else f"{metrics['avg_confidence']:.4f}",
    )
    col_latency.metric(
        "平均推理耗时",
        "N/A" if metrics["avg_latency"] is None else f"{metrics['avg_latency']:.4f} ms",
    )


def show_distribution_charts(df: pd.DataFrame) -> None:
    if df is None or df.empty or "label" not in df.columns:
        st.info("暂无可视化数据。")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.write("#### 情感分布")
        label_series = get_column_series(df, "label")
        label_counts = label_series.value_counts()

        fig, ax = plt.subplots()
        ax.bar(label_counts.index.tolist(), label_counts.values.tolist())
        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Count")
        ax.set_title("Sentiment Count")
        st.pyplot(fig)

    with col2:
        st.write("#### 风险等级分布")

        if "risk_level" in df.columns:
            risk_series = get_column_series(df, "risk_level")
            risk_counts = risk_series.value_counts()

            fig, ax = plt.subplots()
            ax.bar(risk_counts.index.tolist(), risk_counts.values.tolist())
            ax.set_xlabel("Risk Level")
            ax.set_ylabel("Count")
            ax.set_title("Risk Level Count")
            st.pyplot(fig)
        else:
            st.info("当前结果暂无风险等级字段。")

    if "confidence" in df.columns:
        confidence_series = pd.to_numeric(
            get_column_series(df, "confidence"),
            errors="coerce",
        ).dropna()

        if len(confidence_series) > 0:
           st.write("#### 置信度分布")

        fig, ax = plt.subplots()
        ax.hist(confidence_series, bins=20)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Frequency")
        ax.set_title("Confidence Distribution")
        st.pyplot(fig)


def prepare_prediction_dataframe(
    prediction_results: list[dict],
    data_source: str,
) -> pd.DataFrame:
    prepared_df = pd.DataFrame(prediction_results)
    prepared_df = add_business_fields(prepared_df)

    append_history(prepared_df, source=data_source)
    save_latest_results(prepared_df)

    return prepared_df


st.sidebar.title("Sentiment Lite")
st.sidebar.caption("轻量级用户反馈情绪分析平台")

page = st.sidebar.radio(
    "页面导航",
    [
        "业务仪表盘",
        "单条文本分析",
        "批量文件分析",
        "负面反馈中心",
        "历史记录",
        "报告导出",
        "模型管理",
        "系统说明",
    ],
)

selected_model = st.sidebar.selectbox(
    "选择模型",
    ["ImprovedLR", "LogisticRegression"],
    index=0,
)

model_name = str(selected_model or "ImprovedLR")

st.sidebar.divider()
st.sidebar.info(
    "面向电商评论、客服文本、用户反馈和社交媒体短文本的轻量级情绪识别与负面预警工具。"
)

st.title("Sentiment Lite 智能评论情感分析平台")
st.caption("批量情绪识别 · 负面反馈筛选 · 风险分级 · 历史记录 · 分析报告导出")

try:
    predictor = load_predictor()
except Exception as exc:
    predictor = None
    st.error(f"模型加载失败：{exc}")
    st.info(
        "请确认 saved_models/ 下存在 lr_model.pkl、improved_lr_model.pkl、"
        "tfidf_vectorizer.pkl。若不存在，请先运行 python train.py。"
    )


if page == "业务仪表盘":
    st.subheader("业务总览")

    latest_df = get_latest_results()
    history_df = load_history()

    if latest_df.empty and history_df.empty:
        st.info("暂无分析数据。请先进入“单条文本分析”或“批量文件分析”运行一次预测。")
    else:
        source = st.radio("数据来源", ["最近一次分析", "全部历史记录"], horizontal=True)

        display_df = latest_df if source == "最近一次分析" and not latest_df.empty else history_df

        show_dashboard_metrics(display_df)

        st.divider()
        show_distribution_charts(display_df)

        st.write("### 重点负面反馈 Top 10")
        negative_df = filter_negative_feedback(display_df).head(10)

        if negative_df.empty:
            st.success("当前数据中暂无负面反馈。")
        else:
            cols = [
                "original_text",
                "label",
                "confidence",
                "risk_level",
                "suggestion",
                "status",
            ]
            st.dataframe(
                negative_df[[c for c in cols if c in negative_df.columns]],
                use_container_width=True,
            )


elif page == "单条文本分析":
    st.subheader("单条文本情感分析")

    user_input = st.text_area(
        "请输入评论、客服记录或用户反馈：",
        height=160,
        placeholder="例如：The product arrived late and the service was disappointing.",
    )

    if st.button("开始分析", type="primary", disabled=predictor is None):
        if not user_input.strip():
            st.warning("请输入文本后再分析。")
        else:
            raw_results = predictor.predict_batch([user_input], model_name=model_name)
            result_df = prepare_prediction_dataframe(raw_results, data_source="single_text")
            row = result_df.iloc[0]

            st.success("分析完成")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("情感结果", row["label"])
            c2.metric(
                "置信度",
                "N/A" if pd.isna(row["confidence"]) else f"{row['confidence']:.4f}",
            )
            c3.metric("风险等级", row["risk_level"])
            c4.metric("推理耗时", f"{row['latency_ms']:.4f} ms")

            st.write("### 业务处理建议")
            st.info(row["suggestion"])

            st.write("### 文本详情")
            st.write("**原始文本：**")
            st.write(row["original_text"])

            st.write("**清洗后文本：**")
            st.code(row["cleaned_text"])

            st.download_button(
                "下载本次分析结果 CSV",
                to_csv_bytes(result_df),
                file_name="single_prediction_result.csv",
                mime="text/csv",
            )


elif page == "批量文件分析":
    st.subheader("批量文件情感分析")

    uploaded_file = st.file_uploader(
        "上传 CSV / Excel 文件。文件需要包含 text 列。",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is not None:
        try:
            input_df = read_uploaded_table(uploaded_file)
        except Exception as exc:
            st.error(f"文件读取失败：{exc}")
            st.stop()

        st.write("### 原始数据预览")
        st.dataframe(input_df.head(), use_container_width=True)

        if "text" not in input_df.columns:
            st.error("文件中必须包含 text 列。")
        elif st.button("开始批量分析", type="primary", disabled=predictor is None):
            texts = input_df["text"].astype(str).tolist()

            raw_results = predictor.predict_batch(texts, model_name=model_name)
            result_df = pd.DataFrame(raw_results)
            result_df = add_business_fields(result_df)

            metadata_df = input_df.drop(columns=["text"]).copy()

            # 如果原始文件中有 label 列，说明它是真实标签。
            # 为了避免和模型预测结果 label 重名，这里改成 true_label。
            if "label" in metadata_df.columns:
                metadata_df = metadata_df.rename(columns={"label": "true_label"})

            if not metadata_df.empty:
                merged_df = pd.concat(
                    [
                        metadata_df.reset_index(drop=True),
                        result_df.reset_index(drop=True),
                    ],
                    axis=1,
                )
            else:
                merged_df = result_df

            append_history(result_df, source=uploaded_file.name)
            save_latest_results(merged_df)

            st.success("批量分析完成")

            show_dashboard_metrics(merged_df)

            st.divider()
            show_distribution_charts(merged_df)

            st.write("### 分析结果")
            st.dataframe(merged_df, use_container_width=True)

            st.download_button(
                "下载完整分析结果 CSV",
                to_csv_bytes(merged_df),
                file_name="sentiment_analysis_results.csv",
                mime="text/csv",
            )

            negative_df = filter_negative_feedback(merged_df)

            if not negative_df.empty:
                st.download_button(
                    "下载负面反馈清单 CSV",
                    to_csv_bytes(negative_df),
                    file_name="negative_feedback_list.csv",
                    mime="text/csv",
                )


elif page == "负面反馈中心":
    st.subheader("负面反馈中心")

    latest_df = get_latest_results()
    history_df = load_history()

    if latest_df.empty and history_df.empty:
        st.info("暂无分析数据。请先运行单条或批量分析。")
    else:
        source = st.radio("数据来源", ["最近一次分析", "全部历史记录"], horizontal=True)

        base_df = latest_df if source == "最近一次分析" and not latest_df.empty else history_df

        risk_level = st.selectbox(
            "风险等级筛选",
            ["全部", "高风险", "中风险", "低风险"],
        )

        negative_df = filter_negative_feedback(base_df, risk_level=risk_level)

        if negative_df.empty:
            st.success("当前筛选条件下暂无负面反馈。")
        else:
            st.write(f"共筛选出 {len(negative_df)} 条负面反馈。")

            cols = [
                "created_at",
                "source",
                "original_text",
                "confidence",
                "risk_level",
                "suggestion",
                "status",
            ]

            st.dataframe(
                negative_df[[c for c in cols if c in negative_df.columns]],
                use_container_width=True,
            )

            st.download_button(
                "下载当前负面反馈清单 CSV",
                to_csv_bytes(negative_df),
                file_name="filtered_negative_feedback.csv",
                mime="text/csv",
            )


elif page == "历史记录":
    st.subheader("历史分析记录")

    history_df = load_history()

    if history_df.empty:
        st.info("暂无历史记录。")
    else:
        show_dashboard_metrics(history_df)

        st.write("### 历史明细，最多显示最近 500 条")
        st.dataframe(history_df.tail(500), use_container_width=True)

        st.download_button(
            "下载全部历史记录 CSV",
            to_csv_bytes(history_df),
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        with st.expander("危险操作：清空历史记录"):
            st.warning("清空后无法在本系统内恢复，请先下载备份。")

            if st.button("确认清空历史记录"):
                clear_history()
                st.success("历史记录已清空。")
                st.rerun()


elif page == "报告导出":
    st.subheader("分析报告导出")

    latest_df = get_latest_results()
    history_df = load_history()

    if latest_df.empty and history_df.empty:
        st.info("暂无可导出的分析数据。")
    else:
        source = st.radio("报告数据来源", ["最近一次分析", "全部历史记录"], horizontal=True)

        report_df = latest_df if source == "最近一次分析" and not latest_df.empty else history_df
        report_text = generate_markdown_report(report_df)

        st.write("### 报告摘要")

        preview_lines = report_text.splitlines()
        preview_text = "\n".join(preview_lines[:35])

        st.markdown(preview_text)

        with st.expander("查看完整报告"):
            st.markdown(report_text)

        st.download_button(
            "下载 Markdown 报告",
            report_text.encode("utf-8"),
            file_name="sentiment_analysis_report.md",
            mime="text/markdown",
        )

        if st.button("保存报告到本地 data/reports 目录"):
            path = save_markdown_report(report_df)
            st.success(f"报告已保存：{path}")


elif page == "模型管理":
    st.subheader("模型管理")

    model_dir = Path(CONFIG["model_dir"])
    model_files = [
        "lr_model.pkl",
        "improved_lr_model.pkl",
        "tfidf_vectorizer.pkl",
        "training_metrics.csv",
    ]

    st.write("### 模型文件状态")

    status_rows = []

    for filename in model_files:
        path = model_dir / filename

        status_rows.append(
            {
                "文件": filename,
                "是否存在": "是" if path.exists() else "否",
                "大小 KB": round(path.stat().st_size / 1024, 2) if path.exists() else None,
            }
        )

    st.dataframe(pd.DataFrame(status_rows), use_container_width=True)

    metrics_path = model_dir / "training_metrics.csv"

    if metrics_path.exists():
        st.write("### 最近训练指标")
        st.dataframe(pd.read_csv(metrics_path), use_container_width=True)

    st.write("### 重新训练命令")
    st.code(
        "python train.py --dataset sst --max-features 10000 --ngram 1,2",
        language="bash",
    )

    st.info(
        "商业版只保留模型训练入口，不再保留论文消融实验、参数实验和多数据集实验页面。"
    )


elif page == "系统说明":
    st.subheader("系统说明")

    st.markdown(
        """
## 1. 产品定位

Sentiment Lite 是一个轻量级文本情感分析工具，面向电商评论、客服文本、用户反馈和社交媒体短文本，提供批量情绪识别、负面反馈筛选、统计看板和报告导出能力。

## 2. 核心功能

- 单条文本情感分析
- CSV / Excel 批量文件分析
- 负面反馈风险分级
- 高风险负面反馈筛选
- 历史记录保存
- Markdown 分析报告导出
- 本地模型管理与重新训练

## 3. 模型说明

- LogisticRegression：基于 TF-IDF 的轻量级逻辑回归模型
- ImprovedLR：融合 TF-IDF 与情感统计特征的改进逻辑回归模型
"""
    )