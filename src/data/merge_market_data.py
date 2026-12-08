import argparse
from pathlib import Path

import yaml

import numpy as np
import pandas as pd

if __package__:
    from .universe import ROOT, load_universe
else:
    from universe import ROOT, load_universe


PILOT_TICKERS = ["AAPL", "AMZN", "TSLA"]


def main(title_filter=False, config=None):
    if config is None:
        tickers = PILOT_TICKERS
        data_dir = ROOT / "src/data"
    else:
        tickers, _ = load_universe(config)
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        data_dir = ROOT / "src/data" / settings.get("data_subdir", config.stem)

    suffix = "_title_filtered" if title_filter else ""
    news_df = pd.read_parquet(data_dir / f"yahoo_daily_features{suffix}.parquet")
    news_df["trading_date"] = pd.to_datetime(news_df["trading_date"]).dt.date

    prices_df = pd.concat(
        [pd.read_parquet(data_dir / "market" / f"{ticker}.parquet") for ticker in tickers],
        ignore_index=True,
    )
    prices_df["trading_date"] = pd.to_datetime(prices_df["trading_date"]).dt.date
    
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
    
    output_path = data_dir / f"stock_news_merged{suffix}.parquet"
    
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
    parser.add_argument("--config", type=Path)
    
    args = parser.parse_args()
    main(title_filter=args.title_filter, config=args.config)