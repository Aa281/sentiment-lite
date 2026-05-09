from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_imdb_split(path: Path) -> pd.DataFrame:
    rows = []

    for label_dir, label in [("pos", 1), ("neg", 0)]:
        folder = path / label_dir

        if not folder.exists():
            raise FileNotFoundError(f"未找到目录：{folder}")

        for file_path in folder.glob("*.txt"):
            rows.append(
                {
                    "text": file_path.read_text(
                        encoding="utf-8",
                        errors="ignore",
                    ),
                    "label": label,
                }
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Convert IMDb raw dataset to data/imdb.csv")

    parser.add_argument(
        "--raw-dir",
        default="raw_data/imdb",
        help="包含 train/ 和 test/ 的 IMDb 原始目录",
    )

    parser.add_argument(
        "--output",
        default="data/imdb.csv",
    )

    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)

    train_df = load_imdb_split(raw_dir / "train")
    test_df = load_imdb_split(raw_dir / "test")

    df = pd.concat([train_df, test_df], ignore_index=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"IMDb dataset converted: {output} ({len(df)} rows)")


if __name__ == "__main__":
    main()