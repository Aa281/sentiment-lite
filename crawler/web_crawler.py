from __future__ import annotations

import time
from typing import Iterable

import pandas as pd
import requests
from bs4 import BeautifulSoup


def fetch_page_texts(
    url: str,
    css_selector: str,
    timeout: int = 10,
    sleep_seconds: float = 1.0,
) -> list[str]:
    """
    抓取公开网页中的文本。

    注意：
    - 仅用于允许抓取的公开网页
    - 不绕过登录、验证码、反爬限制
    - 不高频请求
    """
    headers = {
        "User-Agent": "SentimentLiteCrawler/1.0"
    }

    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    elements = soup.select(css_selector)

    time.sleep(sleep_seconds)

    return [element.get_text(strip=True) for element in elements if element.get_text(strip=True)]


def crawl_urls(
    urls: Iterable[str],
    css_selector: str,
) -> pd.DataFrame:
    rows = []

    for url in urls:
        try:
            texts = fetch_page_texts(url, css_selector)

            for text in texts:
                rows.append(
                    {
                        "source_url": url,
                        "text": text,
                    }
                )

        except Exception as exc:
            rows.append(
                {
                    "source_url": url,
                    "text": "",
                    "error": str(exc),
                }
            )

    return pd.DataFrame(rows)