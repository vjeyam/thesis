"""Shortlist six-month news windows without calling the API."""
import json
from pathlib import Path

import pandas as pd

from llm_sentiment import PROMPT, digest

TICKERS = ["AAPL", "AMZN", "TSLA"]
MODEL = "gpt-4.1-mini-2025-04-14"
PILOT = Path("results/llm_sentiment_pilot")


def main():
    cached = set()
    for split in ("development", "evaluation"):
        path = PILOT / f"{split}_predictions.jsonl"
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                config = row["config"]
                if config["model"] == MODEL and config["prompt"] == PROMPT:
                    cached.add((row["article_id"], row["input_hash"]))

    news = pd.read_parquet(
        "src/data/yahoo_news_cleaned.parquet",
        columns=["article_id", "date_publish", "title", "maintext", "mentioned_companies"],
    )
    news["day"] = pd.to_datetime(news["date_publish"], utc=True, errors="coerce").dt.floor("D")
    news = news.dropna(subset=["day", "article_id"])
    news = news[news["maintext"].map(lambda text: isinstance(text, str) and bool(text.strip()))]
    mentions = news.explode("mentioned_companies").rename(columns={"mentioned_companies": "ticker"})
    mentions = mentions.loc[mentions["ticker"].isin(TICKERS)].copy()
    if mentions.empty:
        raise SystemExit("No eligible articles found for AAPL, AMZN, or TSLA.")
    mentions["score_key"] = [
        (article_id, digest({"title": None if pd.isna(title) else title, "maintext": body}))
        for article_id, title, body in zip(mentions.article_id, mentions.title, mentions.maintext)
    ]

    first = mentions["day"].min().replace(day=1)
    last = mentions["day"].max()
    windows = []
    for start in pd.date_range(first, last, freq="MS"):
        end = start + pd.DateOffset(months=6)
        if end > last + pd.Timedelta(days=1):
            break
        sample = mentions.loc[(mentions["day"] >= start) & (mentions["day"] < end)]
        keys = set(sample["score_key"])
        grouped = sample.groupby("ticker")
        article_counts = grouped["article_id"].nunique().reindex(TICKERS, fill_value=0)
        day_counts = grouped["day"].nunique().reindex(TICKERS, fill_value=0)
        windows.append({
            "start_utc": start.date(),
            "end_utc_exclusive": end.date(),
            "unique_inputs": len(keys),
            "reuse": len(keys & cached),
            "new_calls": len(keys - cached),
            **{f"{ticker}_articles": article_counts[ticker] for ticker in TICKERS},
            **{f"{ticker}_news_days": day_counts[ticker] for ticker in TICKERS},
            "min_news_days": day_counts.min(),
        })

    if not windows:
        raise SystemExit("The local file does not cover a complete six-month window.")
    report = pd.DataFrame(windows).sort_values(
        ["min_news_days", "new_calls"], ascending=[False, True]
    )
    PILOT.mkdir(parents=True, exist_ok=True)
    output = PILOT / "coverage_windows.csv"
    report.to_csv(output, index=False)
    print(f"Saved {len(report)} windows to {output}")
    print(f"Cached inputs for the same model and prompt: {len(cached)}")
    columns = ["start_utc", "end_utc_exclusive", "new_calls", "min_news_days"]
    print(report[columns].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
