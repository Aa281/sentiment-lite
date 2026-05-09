from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def extract_text(tree: str) -> str:
    words = re.findall(r"[A-Za-z']+", tree)

    return " ".join(words)


def extract_label(tree: str):
    match = re.search(r"\((\d)", tree)

    if not match:
        return None

    label = int(match.group(1))

    return 1 if label > 0 else 0


def load_file(path: Path) -> pd.DataFrame:
    rows = []

    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            label = extract_label(line)

            if label is None:
                continue

            rows.append(
                {
                    "text": extract_text(line),
                    "label": label,
                }
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Convert SST binary dataset to data/sst.csv")

    parser.add_argument(
        "--raw-dir",
        default="raw_data/sst/binary",
    )

    parser.add_argument(
        "--output",
        default="data/sst.csv",
    )

    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)

    parts = [
        load_file(raw_dir / name)
        for name in [
            "train-binary.txt",
            "dev-binary.txt",
            "test-binary.txt",
        ]
    ]

    df = pd.concat(parts, ignore_index=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"SST dataset converted: {output} ({len(df)} rows)")


if __name__ == "__main__":
    main()