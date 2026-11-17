import re
import argparse

import pandas as pd
import pandas_market_calendars as mcal

INPUT_PATH = "src/data/yahoo_news_cleaned.parquet"

TICKERS = ["AAPL", "AMZN", "TSLA"]

TITLE_PATTERNS = {
    "AAPL": r"\b(?:Apple|AAPL)\b",
    "AMZN": r"\b(?:Amazon|AMZN)\b",
    "TSLA": r"\b(?:Tesla|TSLA)\b",
}

SENTIMENT_COLUMNS = [
    "sentiment_negative",
    "sentiment_neutral",
    "sentiment_positive",
]

EMOTION_COLUMNS = [
    "emotion_anger",
    "emotion_disgust",
    "emotion_fear",
    "emotion_joy",
    "emotion_sadness",
    "emotion_surprise",
    "emotion_neutral",
]

FEATURE_COLUMNS = SENTIMENT_COLUMNS + EMOTION_COLUMNS


def is_title_relevant(title, ticker):
    """Return True when the title names the target company."""
    if not isinstance(title, str):
        return False

    pattern = TITLE_PATTERNS.get(ticker)

    if pattern is None:
        return False

    return bool(
        re.search(pattern, title, flags=re.IGNORECASE)
    )


def remove_midnight_articles(df):
    """
    Exclude articles timestamped exactly at 00:00:00 UTC.

    Such timestamps may represent missing or imputed
    publication times.
    """
    timestamps = df["date_publish"]

    midnight_mask = (
        timestamps.dt.hour.eq(0)
        & timestamps.dt.minute.eq(0)
        & timestamps.dt.second.eq(0)
        & timestamps.dt.microsecond.eq(0)
    )

    print(
        f"\nArticles with midnight timestamps: "
        f"{midnight_mask.sum():,}"
    )

    return df.loc[~midnight_mask].copy()


def main(title_filter=False, exclude_midnight=False):
    df = pd.read_parquet(INPUT_PATH)

    # Keep articles with valid publication timestamps
    df["date_publish"] = pd.to_datetime(
        df["date_publish"],
        utc=True,
        errors="coerce",
    )
    df = df.dropna(subset=["date_publish"])
    
    if exclude_midnight:
        df = remove_midnight_articles(df)

    # Construct NYSE trading sessions
    nyse = mcal.get_calendar("NYSE")

    schedule = nyse.schedule(
        start_date="2017-01-01",
        end_date="2024-01-10",
    )

    sessions = pd.DataFrame({
        "trading_date": pd.to_datetime(schedule.index).date,
        "market_close": schedule["market_close"].values,
    })

    sessions["market_close"] = pd.to_datetime(
        sessions["market_close"],
        utc=True,
    )

    # Assign each article to the first trading-day market close occurring after publication.
    # After-close and weekend articles are assigned to the next trading session.
    df = pd.merge_asof(
        df.sort_values("date_publish"),
        sessions.sort_values("market_close"),
        left_on="date_publish",
        right_on="market_close",
        direction="forward",
        allow_exact_matches=True,
    )

    df = df.dropna(subset=["trading_date"])

    # Create one row per company mentioned in an article
    df = df.explode("mentioned_companies")

    # Keep only our selected stocks
    df = df[
        df["mentioned_companies"].isin(TICKERS)
    ].copy()

    df = df.rename(
        columns={"mentioned_companies": "ticker"}
    )

    # Filter articles based on title relevance
    print("\nArticles before title filtering:")
    print(df.groupby("ticker").size().reindex(TICKERS, fill_value=0))

    if title_filter:
        df = df[
            df.apply(
                lambda row: is_title_relevant(
                    row["title"], row["ticker"]
                ),
                axis=1,
            )
        ].copy()

    print("\nArticles after optional filtering:")
    print(df.groupby("ticker").size().reindex(TICKERS, fill_value=0))

    # Remove duplicate ticker/article/day combinations
    df = df.drop_duplicates(
        subset=[
            "article_id",
            "ticker",
            "trading_date",
        ]
    )

    # Aggregate article sentiment and emotion probabilities by stock and trading day
    daily = (
        df.groupby(["ticker", "trading_date"])
        .agg(
            **{
                col: (col, "mean")
                for col in FEATURE_COLUMNS
            },
            news_count=("article_id", "count"),
        )
        .reset_index()
    )

    # Keep all NYSE trading days, including days without matching articles
    trading_dates = sessions[
        (
            sessions["trading_date"]
            >= pd.Timestamp("2017-01-01").date()
        )
        & (
            sessions["trading_date"]
            <= pd.Timestamp("2023-12-29").date()
        )
    ][["trading_date"]].copy()

    all_rows = pd.MultiIndex.from_product(
        [
            TICKERS,
            trading_dates["trading_date"],
        ],
        names=["ticker", "trading_date"],
    ).to_frame(index=False)

    daily = all_rows.merge(
        daily,
        on=["ticker", "trading_date"],
        how="left",
        validate="one_to_one",
    )

    # Distinguish days with news from days without news
    daily["has_news"] = (
        daily["news_count"]
        .notna()
        .astype(int)
    )

    daily["news_count"] = (
        daily["news_count"]
        .fillna(0)
        .astype(int)
    )

    # Zero is a missing-news placeholder, not a neutral sentiment classification
    for col in FEATURE_COLUMNS:
        daily[col] = daily[col].fillna(0.0)
    
    suffix = ""
    
    if title_filter:
        suffix += "_title_filtered"
  
    if exclude_midnight:
        suffix += "_no_midnight"
        
    output_path = f"src/data/yahoo_daily_features{suffix}.parquet"
      
    daily.to_parquet(output_path, index=False)
    print(f"\nSaved: {output_path}")

    print("\nCoverage by stock:")
    print(
        daily.groupby("ticker").agg(
            trading_days=("trading_date", "size"),
            days_with_news=("has_news", "sum"),
            total_articles=("news_count", "sum"),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--title-filter",
        action="store_true",
        help="Keep only articles naming the target company in the title",
    )
    parser.add_argument(
        "--exclude-midnight",
        action="store_true",
        help="Exclude articles with potentially imprecise midnight timestamps",
    )

    args = parser.parse_args()
    main(
        title_filter=args.title_filter,
        exclude_midnight=args.exclude_midnight,
    )