import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset

if __package__:
    from .universe import DEFAULT_CONFIG, ROOT, load_universe, normalize_symbol
else:
    from universe import DEFAULT_CONFIG, ROOT, load_universe, normalize_symbol


OUTPUT_PATH = ROOT / "src/data/sp500_top50/yahoo_news_cleaned.parquet"

COLUMNS = [
    "article_id",
    "date_publish",
    "title",
    "maintext",
    "mentioned_companies",
    "sentiment",
    "emotion",
]

LABELS = {
    "sentiment": ["negative", "neutral", "positive"],
    "emotion": ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"],
}


def parse_json(value, default):
    if isinstance(value, type(default)):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return default
        if isinstance(parsed, type(default)):
            return parsed
    return default


def select_news(frame, news_symbols):
    frame = frame[COLUMNS].copy()

    def match_companies(value):
        return list(dict.fromkeys(
            news_symbols[symbol]
            for mention in parse_json(value, [])
            if (symbol := normalize_symbol(mention)) in news_symbols
        ))

    frame["mentioned_companies"] = frame["mentioned_companies"].map(match_companies)
    frame = frame.loc[frame["mentioned_companies"].map(bool)].copy()
    frame["date_publish"] = pd.to_datetime(
        frame["date_publish"], utc=True, errors="coerce", format="mixed"
    )

    for field, labels in LABELS.items():
        scores = frame[field].map(lambda value: parse_json(value, {}))
        frame[field] = scores
        for label in labels:
            frame[f"{field}_{label}"] = scores.map(
                lambda value: value.get(label, float("nan"))
            )

    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    tickers, news_symbols = load_universe(args.config)
    dataset = load_dataset("MannSingh/financial-news-theme-kg", "corpus", split="train")
    frame = select_news(dataset.select_columns(COLUMNS).to_pandas(), news_symbols)

    coverage = frame.explode("mentioned_companies").groupby("mentioned_companies").size()
    print(coverage.reindex(tickers, fill_value=0).to_string())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    print(f"Saved {len(frame):,} articles to {args.out}")


if __name__ == "__main__":
    main()