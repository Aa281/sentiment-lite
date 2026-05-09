from __future__ import annotations

import time

import pandas as pd
import schedule

from business.history_manager import append_history
from business.report_generator import save_markdown_report
from business.risk_analyzer import add_business_fields
from crawler.web_crawler import crawl_urls
from utils.predictor import SentimentPredictor


def run_crawl_job(
    urls: list[str],
    css_selector: str,
    model_name: str = "ImprovedLR",
) -> None:
    predictor = SentimentPredictor()

    crawled_df = crawl_urls(urls, css_selector)
    valid_df = crawled_df[crawled_df["text"].astype(str).str.len() > 0].copy()

    if valid_df.empty:
        print("No valid text crawled.")
        return

    raw_results = predictor.predict_batch(
        valid_df["text"].astype(str).tolist(),
        model_name=model_name,
    )

    result_df = add_business_fields(pd.DataFrame(raw_results))
    result_df.insert(0, "source_url", valid_df["source_url"].tolist())

    append_history(result_df, source="scheduled_crawler")
    save_markdown_report(result_df)

    print("Scheduled crawl job finished.")


def start_daily_job(
    urls: list[str],
    css_selector: str,
    run_time: str = "09:00",
) -> None:
    schedule.every().day.at(run_time).do(
        run_crawl_job,
        urls=urls,
        css_selector=css_selector,
    )

    print(f"Scheduler started. Daily run time: {run_time}")

    while True:
        schedule.run_pending()
        time.sleep(30)