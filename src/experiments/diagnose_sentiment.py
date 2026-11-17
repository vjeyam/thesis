import json
import re

import numpy as np
import pandas as pd


DATA_PATH = "src/data/yahoo_news_cleaned.parquet"

TICKERS = ["AAPL", "AMZN", "TSLA"]

SENTIMENT_COLS = [
    "sentiment_negative",
    "sentiment_neutral",
    "sentiment_positive",
]


def contains_ticker(companies, ticker):
    """
    Check whether a ticker appears in the company list.

    Supports Python lists, tuples, NumPy arrays,
    and JSON-formatted strings.
    """
    if isinstance(companies, (list, tuple, np.ndarray)):
        return ticker in companies

    if isinstance(companies, str):
        try:
            parsed = json.loads(companies)
            return (
                isinstance(parsed, list)
                and ticker in parsed
            )
        except json.JSONDecodeError:
            return False

    return False


def main():
    # Load cleaned Yahoo Finance articles
    df = pd.read_parquet(DATA_PATH)

    print(f"Total articles: {len(df):,}")

    # Inspect how Parquet stores company lists
    print("\nCompany column type:")
    print(type(df["mentioned_companies"].iloc[0]))

    print("\nFirst company entry:")
    print(df["mentioned_companies"].iloc[0])

    # Parse publication timestamps
    df["date_publish"] = pd.to_datetime(
        df["date_publish"],
        utc=True,
        errors="coerce",
    )

    # Identify the highest-probability sentiment
    df["dominant_sentiment"] = (
        df[SENTIMENT_COLS]
        .idxmax(axis=1)
        .str.replace(
            "sentiment_", "", regex=False
        )
    )

    # Analyze sentiment separately for each stock
    for ticker in TICKERS:
        stock = df[
            df["mentioned_companies"].apply(
                lambda companies: contains_ticker(
                    companies, ticker
                )
            )
        ].copy()

        print(f"\n{'=' * 40}")
        print(f"{ticker}")
        print(f"Articles: {len(stock):,}")

        if stock.empty:
            continue

        # Distribution of dominant sentiment labels
        print("\nDominant sentiment distribution (%):")

        distribution = (
            stock["dominant_sentiment"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        print(distribution)

        # Mean probabilities across articles
        print("\nAverage sentiment probabilities:")

        averages = (
            stock[SENTIMENT_COLS]
            .mean()
            .round(4)
        )

        print(averages)

        # Display a reproducible sample of articles
        print("\nSample articles:")

        samples = stock.sample(
            n=min(5, len(stock)),
            random_state=42,
        )

        for _, row in samples.iterrows():
            print(f"\nDate: {row['date_publish']}")
            print(f"Title: {row['title']}")
            print(
                "Dominant sentiment: "
                f"{row['dominant_sentiment']}"
            )


if __name__ == "__main__":
    main()
