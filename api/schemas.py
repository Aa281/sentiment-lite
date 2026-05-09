from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class PredictRequest(BaseModel):
    text: str
    model_name: str = "ImprovedLR"


class BatchPredictRequest(BaseModel):
    texts: list[str]
    model_name: str = "ImprovedLR"


class CrawlRequest(BaseModel):
    urls: list[str]
    css_selector: str
    model_name: str = "ImprovedLR"


class BatchPredictResponse(BaseModel):
    total: int
    results: list[dict[str, Any]]