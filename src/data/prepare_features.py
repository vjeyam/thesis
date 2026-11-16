import pandas as pd
import pandas_market_calendars as mcal

INPUT_PATH = "src/data/yahoo_news_cleaned.parquet"
OUTPUT_PATH = "src/data/yahoo_daily_features.parquet"

TICKERS = ["AAPL", "AMZN", "TSLA"]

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


def main():
    df = pd.read_parquet(INPUT_PATH)
    
    df["date_publish"] = pd.to_datetime(
        df["date_publish"], utc=True, errors="coerce"
    )
    df = df.dropna(subset=["date_publish"])
    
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
        sessions["market_close"], utc=True
    )
    
    # Assign each article to the first trading-day close that occurs after its publication.
    # After-close and weekend news are assigned to the following trading sessions
    df = pd.merge_asof(
        df.sort_values("date_publish"),
        sessions.sort_values("market_close"),
        left_on="date_publish",
        right_on="market_close",
        direction="forward",
        allow_exact_matches=True,
    )
    df = df.dropna(subset=["trading_date"])
    
    # Expand company mentions into one row per selected stock. 
    # A multi-compnay article may contribute to multiple tickers.
    df = df.explode("mentioned_companies")
    df = df[
        df["mentioned_companies"].isin(TICKERS)
    ].copy()
    
    df = df.rename(
        columns={"mentioned_companies": "ticker"}
    )
    
    df = df.drop_duplicates(
        subset=["article_id", "ticker", "trading_date"]
    )
    
    # Aggregate article probabilites by day/stock
    daily = (
        df.groupby(["ticker", "trading_date"])
        .agg(
            **{
                col: (col, "mean")
                for col in FEATURE_COLUMNS
            },
            news_count=("article_id", "count")
        ).reset_index()
    )
    
    # Keep every trading day, including days without articles
    trading_dates = sessions[
        (sessions["trading_date"] >= pd.Timestamp("2017-01-01").date())
        & (sessions["trading_date"] <= pd.Timestamp("2023-12-29").date())
    ][["trading_date"]].copy()
    
    all_rows = pd.MultiIndex.from_product(
        [TICKERS, trading_dates["trading_date"]],
        names=["ticker", "trading_date"],
    ).to_frame(index=False)
    
    daily = all_rows.merge(
        daily, on=["ticker", "trading_date"], how="left"
    )
    
    # Missing-news scores are zero placeholders, not evidence of neutral sentiment
    daily["has_news"] = daily["news_count"].notna().astype(int)
    daily["news_count"] = daily["news_count"].fillna(0).astype(int)
    
    for col in FEATURE_COLUMNS:
        daily[col] = daily[col].fillna(0.0)
        
    daily.to_parquet(OUTPUT_PATH, index=False)
    
    print("Saved:", OUTPUT_PATH)
    print("\nCoverage by stock:")
    print(
        daily.groupby("ticker").agg(
            trading_days=("trading_date", "size"),
            days_with_news=("has_news", "sum"),
            total_articles=("news_count", "sum"),
        )
    )
    

if __name__ == "__main__":
    main()