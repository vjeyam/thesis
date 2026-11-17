import argparse

import pandas as pd
import numpy as np
import yfinance as yf

from pathlib import Path

NEWS_PATH = "src/data/yahoo_daily_features.parquet"
OUTPUT_PATH = "src/data/stock_news_merged.parquet"
MARKET_DIR = Path("src/data/market")

TICKERS = ["AAPL", "AMZN", "TSLA"]

START_DATE = "2017-01-01"
END_DATE = "2024-01-01"


def download_prices(ticker):
    print(f"Downloading historical prices for {ticker}...")
    
    stock = yf.Ticker(ticker)
    
    df = stock.history(
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        actions=False,
    )
    
    if df.empty:
        raise ValueError(f"No price data found for {ticker}")
    
    df = df.reset_index()
    
    # Convert the trading timestamp into a calendar date
    df["trading_date"] = pd.to_datetime(
        df["Date"]
    ).dt.date
    
    df["ticker"] = ticker
    
    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })
    
    return df[[
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]]


def main(title_filter=False):
    # Load aggregated data
    news_path = (
        "src/data/yahoo_daily_features_title_filtered.parquet"
        if title_filter
        else "src/data/yahoo_daily_features.parquet"
    )
    
    news_df = pd.read_parquet(news_path)
    
    news_df["trading_date"] = pd.to_datetime(
        news_df["trading_date"]
    ).dt.date
    
    # Download historcial OHLCV for all stocks
    prices_df = pd.concat(
    [
        pd.read_parquet(
            MARKET_DIR / f"{ticker}.parquet"
        )
        for ticker in TICKERS
    ],
    ignore_index=True,
)
    
    # Keep every available market session
    merged = prices_df.merge(
        news_df,
        on=["ticker", "trading_date"],
        how="left",
        validate="one_to_one",
    )
    
    merged = merged.sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)
    
    # Return-based and normalize financial feats
    grouped = merged.groupby("ticker", group_keys=False)
    
    # Previous-session closing return
    merged["daily_return"] = (
        grouped["close"].pct_change(fill_method=None) * 100
    )
    
    # Intraday return: open to close
    merged["intraday_return"] = (
        (merged["close"] / merged["open"] - 1) * 100
    )
    
    # Intraday price range relative to opening price
    merged["high_low_range"] = (
        (merged["high"] - merged["low"])
        / merged["open"] * 100
    )
    
    # Overnight gap relative to previous close
    merged["overnight_return"] = (
        merged["open"]
        / grouped["close"].shift(1) - 1
    ) * 100
    
    # Rolling historical volatility
    merged["volatility_5d"] = (
        merged.groupby("ticker")["daily_return"]
        .transform(
            lambda x: x.rolling(5, min_periods=5).std()
        )
    )
    
    # Volume relative to its historical average
    merged["relative_volume"] = (
        merged["volume"]
        / merged.groupby("ticker")["volume"]
        .transform(
            lambda x: x.rolling(20, min_periods=20).mean()
        )
    )
    
    merged["target_date"] = (
        merged.groupby("ticker")["trading_date"].shift(-1)
    )
    
    # Calculate the next-session closing return
    merged["next_day_return"] = (
        merged.groupby("ticker")["close"].shift(-1)
        / merged["close"] - 1
    ) * 100
    
    # The final trading day has no next-day target
    merged = merged.dropna(
        subset=["next_day_return"]
    ).copy()
    
    # Missing news means no observed news, not neutral
    merged["has_news"] = merged["has_news"].fillna(0).astype(int)
    merged["news_count"] = merged["news_count"].fillna(0).astype(int)
    
    price_feature_columns = [
        "daily_return",
        "intraday_return",
        "high_low_range",
        "overnight_return",
        "volatility_5d",
        "relative_volume",
    ]

    merged = merged.dropna(
        subset=price_feature_columns
    ).copy()
    
    news_columns = [
        col for col in merged.columns
        if col.startswith("sentiment_")
        or col.startswith("emotion_")
    ]
    
    merged[news_columns] = merged[news_columns].fillna(0.0)
    
    # Check for missing or infinite model features
    model_features = (
        price_feature_columns
        + news_columns
        + ["news_count", "has_news"]
    )
    
    assert np.isfinite(
        merged[model_features].to_numpy(dtype=float)
    ).all(), "Invalid values found in model features"
    
    assert not merged.duplicated(
        ["ticker", "trading_date"]
    ).any(), "Duplicate stock/date observations found"
    
    print("\nFeature validation passed...")
    
    output_path = (
        "src/data/stock_news_merged_title_filtered.parquet"
        if title_filter
        else "src/data/stock_news_merged.parquet"
    )
    
    merged.to_parquet(output_path, index=False)
    print("\nCombined dataset saved:", output_path)
    print("\nRows per stock:")
    print(merged.groupby("ticker").size())

    print("\nPreview:")
    print(merged[[
        "ticker",
        "trading_date",
        "close",
        "news_count",
        "sentiment_positive",
        "emotion_fear",
        "next_day_return",
    ]].head(10))
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--title-filter",
        action="store_true",
        help="Use title-filtered Yahoo Finance news",
    )

    args = parser.parse_args()
    main(title_filter=args.title_filter)