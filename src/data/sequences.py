"""Build the chronological datasets shared by the thesis models."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


DATA_PATH = Path("src/data/stock_news_merged.parquet")
TICKERS = ["AAPL", "AMZN", "TSLA"]

PRICE_FEATURES = [
    "daily_return",
    "intraday_return",
    "high_low_range",
    "overnight_return",
    "volatility_5d",
    "relative_volume",
]

NEWS_META = ["news_count", "has_news"]

SENTIMENT_FEATURES = [
    "sentiment_negative",
    "sentiment_neutral",
    "sentiment_positive",
]

EMOTION_FEATURES = [
    "emotion_anger",
    "emotion_disgust",
    "emotion_fear",
    "emotion_joy",
    "emotion_sadness",
    "emotion_surprise",
    "emotion_neutral",
]

SEQUENCE_LENGTH = 10
BATCH_SIZE = 32
TRAIN_END = pd.Timestamp("2021-12-31")
VAL_END = pd.Timestamp("2022-12-31")
CLASS_NAMES = ["decrease", "stable", "increase"]


def prepare_stock(df, ticker):
    """Sort one stock's rows and label its next-session returns."""
    stock = (
        df[df["ticker"] == ticker]
        .sort_values("trading_date")
        .copy()
        .reset_index(drop=True)
    )
    stock["trading_date"] = pd.to_datetime(stock["trading_date"])
    stock["target_date"] = pd.to_datetime(stock["target_date"])
    stock = stock.dropna(subset=["target_date", "next_day_return"]).copy()

    # Compute this stock's movement threshold from training returns only.
    train_returns = stock.loc[stock["target_date"] <= TRAIN_END, "next_day_return"]
    if len(train_returns) == 0:
        raise ValueError(f"No training data for {ticker}")

    sigma = train_returns.std()
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Invalid threshold for {ticker}")

    stock["label"] = np.select(
        [
            stock["next_day_return"] < -sigma,
            stock["next_day_return"] > sigma,
        ],
        [0, 2],
        default=1,
    ).astype(np.int64)

    return stock, sigma


def make_sequences(stock, features, train_start=None, *, return_scaler=False):
    """Build chronological data splits and optionally return the training scaler."""
    dates = pd.to_datetime(stock["trading_date"])
    target_dates = pd.to_datetime(stock["target_date"])
    values = stock[features].to_numpy(dtype=np.float32)
    labels = stock["label"].to_numpy(dtype=np.int64)

    train_mask = target_dates <= TRAIN_END
    if train_start is not None:
        train_start = pd.Timestamp(train_start)
        train_mask = train_mask & (target_dates >= train_start)

    if not train_mask.any():
        raise ValueError("No training observations found for the selected train_start.")

    scaler = StandardScaler()
    scaler.fit(values[train_mask])
    values = scaler.transform(values).astype(np.float32)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values found after scaling.")

    X = []
    y = []
    splits = []

    for end in range(SEQUENCE_LENGTH - 1, len(stock)):
        start = end - SEQUENCE_LENGTH + 1
        target_date = target_dates.iloc[end]

        if target_date <= TRAIN_END:
            split = "train"
        elif target_date <= VAL_END:
            split = "val"
        else:
            split = "test"

        if split == "train" and train_start is not None:
            if target_date < train_start or dates.iloc[start] < train_start:
                continue

        X.append(values[start:end + 1])
        y.append(labels[end])
        splits.append(split)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    splits = np.asarray(splits)

    result = {}
    for split in ("train", "val", "test"):
        mask = splits == split
        if not mask.any():
            raise ValueError(f"No sequences found for '{split}'.")
        result[split] = (X[mask], y[mask])

    return (result, scaler) if return_scaler else result


def make_loader(X, y, shuffle=False):
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)