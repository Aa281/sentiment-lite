from __future__ import annotations

from datasets.imdb_loader import load_imdb
from datasets.sst_loader import load_sst
from datasets.twitter_loader import load_twitter


def load_dataset(name: str):
    name = str(name).lower().strip()

    if name == "imdb":
        return load_imdb()

    if name == "sst":
        return load_sst()

    if name == "twitter":
        return load_twitter()

    raise ValueError("Unsupported dataset. Choose from: imdb / sst / twitter")