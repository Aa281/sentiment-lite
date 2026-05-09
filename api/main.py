from __future__ import annotations

from pathlib import Path

from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from io import BytesIO
from typing import Any, cast

import pandas as pd
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import BatchPredictRequest, BatchPredictResponse, CrawlRequest, PredictRequest
from business.history_manager import append_history, load_history
from business.report_generator import generate_markdown_report
from business.risk_analyzer import add_business_fields, calculate_dashboard_metrics, filter_negative_feedback
from crawler.web_crawler import crawl_urls
from utils.predictor import SentimentPredictor

BASE_DIR = Path(__file__).resolve().parents[1]
WEB_DIST_DIR = BASE_DIR / "web" / "dist"

app = FastAPI(
    title="Sentiment Lite API",
    description="轻量级情感分析后端服务",
    version="1.0.0",
)

app.add_middleware(
    cast(Any, CORSMiddleware),
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = SentimentPredictor()


@app.get("/")
def root():
    if WEB_DIST_DIR.exists():
        return RedirectResponse(url="/ui/")

    return {
        "name": "Sentiment Lite API",
        "status": "running",
        "docs": "http://127.0.0.1:8000/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "sentiment-lite-api",
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    raw_results = predictor.predict_batch(
        [request.text],
        model_name=request.model_name,
    )

    result_df = add_business_fields(pd.DataFrame(raw_results))
    append_history(result_df, source="api_single")

    return result_df.iloc[0].to_dict()


@app.post("/batch_predict", response_model=BatchPredictResponse)
def batch_predict(request: BatchPredictRequest) -> dict[str, Any]:
    raw_results = predictor.predict_batch(
        request.texts,
        model_name=request.model_name,
    )

    result_df = add_business_fields(pd.DataFrame(raw_results))
    append_history(result_df, source="api_batch")

    return {
        "total": len(result_df),
        "results": result_df.to_dict(orient="records"),
    }


@app.post("/upload_csv", response_model=BatchPredictResponse)
async def upload_csv(
    file: UploadFile = File(...),
    model_name: str = Query("ImprovedLR"),
) -> dict[str, Any]:
    file_name = file.filename or "uploaded_file"
    content = await file.read()

    if file_name.lower().endswith(".csv"):
        input_df = pd.read_csv(BytesIO(content))
    elif file_name.lower().endswith((".xlsx", ".xls")):
        input_df = pd.read_excel(BytesIO(content))
    else:
        return {
            "total": 0,
            "results": [
                {
                    "error": "仅支持 CSV / Excel 文件",
                }
            ],
        }

    if "text" not in input_df.columns:
        return {
            "total": 0,
            "results": [
                {
                    "error": "文件必须包含 text 列",
                }
            ],
        }

    raw_results = predictor.predict_batch(
        input_df["text"].astype(str).tolist(),
        model_name=model_name,
    )

    result_df = add_business_fields(pd.DataFrame(raw_results))

    metadata_df = input_df.drop(columns=["text"]).copy()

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

    append_history(result_df, source=file_name)

    return {
        "total": len(merged_df),
        "results": merged_df.to_dict(orient="records"),
    }


@app.get("/history")
def get_history(limit: int = 500) -> dict[str, Any]:
    history_df = load_history(limit=limit)

    return {
        "total": len(history_df),
        "metrics": calculate_dashboard_metrics(history_df),
        "results": history_df.to_dict(orient="records"),
    }


@app.get("/negative_feedback")
def get_negative_feedback(
    risk_level: str = "全部",
    limit: int = 200,
) -> dict[str, Any]:
    history_df = load_history()
    negative_df = filter_negative_feedback(history_df, risk_level=risk_level)

    if limit > 0:
        negative_df = negative_df.head(limit)

    return {
        "total": len(negative_df),
        "results": negative_df.to_dict(orient="records"),
    }


@app.get("/report")
def get_report() -> dict[str, str]:
    history_df = load_history()
    report_text = generate_markdown_report(history_df)

    return {
        "report": report_text,
    }


@app.post("/crawl_and_predict", response_model=BatchPredictResponse)
def crawl_and_predict(request: CrawlRequest) -> dict[str, Any]:
    crawled_df = crawl_urls(
        urls=request.urls,
        css_selector=request.css_selector,
    )

    if crawled_df.empty or "text" not in crawled_df.columns:
        return {
            "total": 0,
            "results": [],
        }

    valid_df = crawled_df[crawled_df["text"].astype(str).str.len() > 0].copy()

    if valid_df.empty:
        return {
            "total": 0,
            "results": [],
        }

    raw_results = predictor.predict_batch(
        valid_df["text"].astype(str).tolist(),
        model_name=request.model_name,
    )

    result_df = add_business_fields(pd.DataFrame(raw_results))

    if "source_url" in valid_df.columns:
        result_df.insert(0, "source_url", valid_df["source_url"].tolist())

    append_history(result_df, source="crawler")

    return {
        "total": len(result_df),
        "results": result_df.to_dict(orient="records"),
    }

if WEB_DIST_DIR.exists():
    app.mount(
        "/ui",
        StaticFiles(directory=WEB_DIST_DIR, html=True),
        name="sentiment-lite-ui",
    )