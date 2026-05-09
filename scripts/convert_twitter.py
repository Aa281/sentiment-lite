from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Convert Sentiment140 Twitter dataset to data/twitter.csv")

    parser.add_argument(
        "--input",
        default="raw_data/twitter/training.1600000.processed.noemoticon.csv",
    )

    parser.add_argument(
        "--output",
        default="data/twitter.csv",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        raise FileNotFoundError(f"未找到文件：{input_path}")

    df = pd.read_csv(
        input_path,
        encoding="latin-1",
        header=None,
    )

    df.columns = [
        "sentiment",
        "id",
        "date",
        "query",
        "user",
        "text",
    ]

    df = df[["text", "sentiment"]].copy()

    df["label"] = df["sentiment"].apply(lambda x: 1 if int(x) == 4 else 0)

    df = df[["text", "label"]]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"Twitter dataset converted: {output} ({len(df)} rows)")


if __name__ == "__main__":
    main()