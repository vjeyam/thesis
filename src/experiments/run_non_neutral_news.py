"""Walk-forward evaluation on trading windows with non-neutral news."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from sklearn.preprocessing import StandardScaler

from src.data import sequences
from src.data.prepare_features import make_title_patterns
from src.data.universe import load_universe
from src.experiments.run_three_emotion_comparison import (
    ALL,
    SENTIMENT,
    THREE,
    features_for,
    fit_variant,
    initialize_output,
    input_fingerprint,
    save_report,
)
from src.experiments.train import SEEDS


def build_filtered_frame(market, articles, tickers, news_symbols):
    news_features = sequences.SENTIMENT_FEATURES + sequences.EMOTION_FEATURES
    emotion_scores = articles[sequences.EMOTION_FEATURES]
    valid = (
        emotion_scores.ge(0).all(axis=1)
        & emotion_scores.le(1).all(axis=1)
        & emotion_scores.max(axis=1).gt(0)
        & articles[sequences.SENTIMENT_FEATURES].ge(0).all(axis=1)
        & articles[sequences.SENTIMENT_FEATURES].le(1).all(axis=1)
    )
    peaks = emotion_scores.max(axis=1)
    unique_max = emotion_scores.eq(peaks, axis=0).sum(axis=1).eq(1)
    articles = articles.loc[valid & unique_max & emotion_scores["emotion_neutral"].lt(peaks)].copy()
    article_count = len(articles)

    articles["date_publish"] = pd.to_datetime(articles["date_publish"], utc=True, errors="coerce")
    articles = articles.dropna(subset=["date_publish", "article_id"])
    articles = articles.explode("mentioned_companies").rename(columns={"mentioned_companies": "ticker"})
    articles = articles.loc[articles["ticker"].isin(tickers)].copy()
    patterns = make_title_patterns(tickers, news_symbols)
    title_matches = [
        isinstance(title, str) and bool(patterns[ticker].search(title))
        for title, ticker in zip(articles["title"], articles["ticker"])
    ]
    articles = articles.loc[np.asarray(title_matches, dtype=bool)].copy()

    schedule = mcal.get_calendar("NYSE").schedule(
        start_date="2017-01-01", end_date="2024-01-10"
    )
    sessions = schedule[["market_close"]].assign(trading_date=schedule.index.normalize())
    sessions["market_close"] = pd.to_datetime(sessions["market_close"], utc=True)
    timed = pd.merge_asof(
        articles.sort_values("date_publish"),
        sessions.reset_index(drop=True).sort_values("market_close"),
        left_on="date_publish", right_on="market_close", direction="forward",
    ).dropna(subset=["trading_date"])
    timed = timed.drop_duplicates(["ticker", "article_id", "trading_date"])

    grouped = timed.groupby(["ticker", "trading_date"])
    daily = grouped[news_features].mean().assign(news_count=grouped.size()).reset_index()
    market = market.loc[market["ticker"].isin(tickers)].copy()
    market["trading_date"] = pd.to_datetime(market["trading_date"]).dt.normalize()
    market["target_date"] = pd.to_datetime(market["target_date"]).dt.normalize()
    market = market.dropna(subset=["target_date", "next_day_return"])
    merged = market.merge(daily, on=["ticker", "trading_date"], how="left", validate="one_to_one")
    merged[news_features] = merged[news_features].fillna(0.0)
    merged["news_count"] = merged["news_count"].fillna(0).astype(int)
    merged["has_news"] = merged["news_count"].gt(0).astype(int)
    print(f"Articles with valid non-neutral emotion scores before title/timing filters: {article_count:,}")
    print(f"Retained article–ticker assignments on available market dates: {merged.news_count.sum():,}")
    return merged


def walk_forward_blocks(frame, fold_count=5, validation_sessions=252):
    dates = pd.DatetimeIndex(frame["target_date"].drop_duplicates()).sort_values()
    test_dates = dates[dates > sequences.VAL_END]
    if len(test_dates) < fold_count:
        raise ValueError("Not enough E2a test dates for five chronological blocks.")
    for fold, dates_in_fold in enumerate(np.array_split(test_dates.to_numpy(), fold_count), start=1):
        first_test = pd.Timestamp(dates_in_fold[0])
        previous_dates = dates[dates < first_test]
        if len(previous_dates) <= validation_sessions:
            raise ValueError("Not enough prior dates for training and validation.")
        yield fold, previous_dates[-validation_sessions], first_test, pd.Timestamp(dates_in_fold[-1])


def make_fold_data(stock, features, val_start, test_start, test_end):
    target_dates = stock["target_date"]
    train = target_dates.lt(val_start)
    validation = target_dates.ge(val_start) & target_dates.lt(test_start)
    test = target_dates.between(test_start, test_end) & stock["article_window"]
    sigma = stock.loc[train, "next_day_return"].std()
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid fold training threshold.")

    n = sequences.SEQUENCE_LENGTH
    has_news = stock["article_window"]
    date_masks = {
        "train": (train & has_news).iloc[n - 1:],
        "val": (validation & has_news).iloc[n - 1:],
        "test": test.iloc[n - 1:],
    }
    values = stock[features].to_numpy(dtype=np.float32)
    scaled = StandardScaler().fit(values[train]).transform(values).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(scaled, n, axis=0).swapaxes(1, 2)
    returns = stock["next_day_return"].iloc[n - 1:].to_numpy()
    labels = np.select([returns < -sigma, returns > sigma], [0, 2], default=1).astype(np.int64)

    data = {
        name: (np.ascontiguousarray(windows[mask]), labels[mask])
        for name, mask in date_masks.items()
    }
    rows = stock.iloc[n - 1:].loc[date_masks["test"]].copy()
    rows["label"] = data["test"][1]
    return data, rows, sigma


def load_selection(path, data_hash, tickers):
    settings = json.loads(path.with_name("run_settings.json").read_text())
    if (
        settings.get("experiment") != "three_emotion_comparison"
        or settings.get("data_sha256") != data_hash
        or settings.get("tickers") != tickers
        or settings.get("val_end") != str(sequences.VAL_END.date())
    ):
        raise ValueError("Model selection must come from Experiment 1 on the same data and ticker config.")
    table = pd.read_csv(path)
    winners = table.loc[table["selected"].eq(True), "variant"].tolist()
    if len(winners) != 1 or winners[0] not in (ALL, THREE):
        raise ValueError("Expected one valid winner in Experiment 1's model_selection.csv.")
    return winners[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Original E2a merged market/news parquet")
    parser.add_argument("--articles", required=True, type=Path, help="Cleaned article-level news parquet")
    parser.add_argument("--selection", required=True, type=Path, help="Experiment 1 model_selection.csv")
    parser.add_argument("--out", default=Path("results/e2b_non_neutral_news"), type=Path)
    args = parser.parse_args(argv)

    tickers, symbols = load_universe(args.config)
    data_hash = input_fingerprint(args.data)
    winner = load_selection(args.selection, data_hash, tickers)
    initialize_output(args.out, {
        "experiment": "non_neutral_news",
        "data_sha256": data_hash,
        "articles_sha256": input_fingerprint(args.articles),
        "config_sha256": input_fingerprint(args.config),
        "tickers": tickers,
        "seeds": list(SEEDS),
        "selected_variant": winner,
        "folds": 5,
        "validation_sessions": 252,
        "original_val_end": str(sequences.VAL_END.date()),
    })
    market = pd.read_parquet(args.data, columns=[
        "ticker", "trading_date", "target_date", "next_day_return", *sequences.PRICE_FEATURES
    ])
    articles = pd.read_parquet(args.articles, columns=[
        "article_id", "title", "date_publish", "mentioned_companies",
        *sequences.SENTIMENT_FEATURES, *sequences.EMOTION_FEATURES,
    ])
    frame = build_filtered_frame(market, articles, tickers, symbols)
    runs, coverage = [], []
    for fold, val_start, test_start, test_end in walk_forward_blocks(frame):
        print(f"Fold {fold} testing {test_start.date()} through {test_end.date()}", flush=True)
        for ticker in tickers:
            stock = frame.loc[frame["ticker"].eq(ticker)].sort_values("trading_date").copy()
            stock["article_window"] = stock["has_news"].rolling(sequences.SEQUENCE_LENGTH).max().eq(1)
            fold_rows = stock.iloc[sequences.SEQUENCE_LENGTH - 1:]
            in_test = fold_rows["target_date"].between(test_start, test_end)
            eligible = in_test & fold_rows["article_window"]
            coverage_row = {
                "fold": fold, "ticker": ticker, "val_start": val_start,
                "test_start": test_start, "test_end": test_end,
                "test_windows": int(in_test.sum()), "test_windows_with_news": int(eligible.sum()),
            }
            coverage.append(coverage_row)
            if not eligible.any():
                coverage_row["status"] = "no_test_windows_with_news"
                continue
            for variant in (SENTIMENT, winner):
                inputs, features = features_for(stock, variant)
                data, test_rows, sigma = make_fold_data(inputs, features, val_start, test_start, test_end)
                train_labels, val_labels = data["train"][1], data["val"][1]
                coverage_row["train_windows_with_news"] = len(train_labels)
                coverage_row["validation_windows_with_news"] = len(val_labels)
                missing = np.bincount(train_labels, minlength=3) == 0
                if missing.any() or not len(val_labels):
                    coverage_row["status"] = (
                        "missing_training_class" if missing.any() else "no_validation_windows_with_news"
                    )
                    break
                coverage_row["status"] = "evaluated"
                runs.extend(fit_variant(args.out, fold, ticker, variant, data, test_rows, sigma))

    pd.DataFrame(coverage).to_csv(args.out / "coverage_by_stock_fold.csv", index=False)
    save_report(args.out, runs)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
