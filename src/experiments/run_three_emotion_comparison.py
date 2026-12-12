"""Compare three retained emotions with all seven on the original E2a splits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import sequences
from src.data.universe import load_universe
from src.experiments.train import SEEDS, predict, train_transformer
from src.models.model import PackedMarketNewsTransformer


ALL = "market_sentiment_all_emotions"
THREE = "market_sentiment_three_emotions"
SENTIMENT = "market_sentiment"
RETAINED = ["emotion_fear", "emotion_disgust", "emotion_anger"]
KEY = ["fold", "ticker", "variant", "seed"]
ACCURACIES = ["test_accuracy_pct", "down_accuracy_pct", "neutral_accuracy_pct", "up_accuracy_pct"]


def features_for(stock, variant):
    features = sequences.PRICE_FEATURES + sequences.SENTIMENT_FEATURES
    if variant == ALL:
        return stock, features + sequences.EMOTION_FEATURES
    if variant == SENTIMENT:
        return stock, features

    stock = stock.copy()
    has_news = stock["has_news"].eq(1)
    scores = stock.loc[has_news, RETAINED]
    mass = scores.sum(axis=1)
    stock.loc[has_news, RETAINED] = scores.div(mass.where(mass.gt(0)), axis=0).fillna(
        1 / len(RETAINED)
    )
    stock.loc[~has_news, RETAINED] = 0.0
    return stock, features + RETAINED


def input_fingerprint(path):
    with Path(path).open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def initialize_output(out, settings):
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / "run_settings.json"
    if metadata.exists() and json.loads(metadata.read_text()) != settings:
        raise ValueError(f"{out} already contains a different run. Choose a new --out directory.")
    if not metadata.exists() and (out / "runs").exists():
        raise ValueError(f"Run settings are missing from {out}. Choose a new --out directory.")
    metadata.write_text(json.dumps(settings, indent=2) + "\n")
    (out / "runs").mkdir(exist_ok=True)


def fit_variant(out, fold, ticker, variant, data, test_rows, sigma):
    market_size = len(sequences.PRICE_FEATURES)

    def factory(input_size, **kwargs):
        return PackedMarketNewsTransformer(market_size, input_size - market_size)

    for seed in SEEDS:
        path = out / "runs" / f"{fold}_{ticker}_{variant}_{seed}.csv"
        if path.exists():
            yield pd.read_csv(path)
            continue

        model, best_epoch = train_transformer(
            data, data["train"][0].shape[2], seed, model_factory=factory
        )
        validation_actual, validation_pred = predict(model, sequences.make_loader(*data["val"]))
        actual, predicted = predict(model, sequences.make_loader(*data["test"]))
        if not np.array_equal(actual, test_rows["label"].to_numpy()):
            raise ValueError(f"{ticker} fold {fold}: test dates and labels do not align.")

        predictions = test_rows[["trading_date", "target_date", "article_window"]].assign(
            fold=fold, ticker=ticker, variant=variant, seed=seed,
            actual=actual, predicted=predicted, best_epoch=best_epoch,
            training_sigma=sigma, val_correct=int((validation_actual == validation_pred).sum()),
            val_examples=len(validation_actual),
        )
        temporary = path.with_suffix(".tmp")
        predictions.to_csv(temporary, index=False, date_format="%Y-%m-%d")
        temporary.replace(path)
        print(
            f"Fold {fold} {ticker} {variant} seed {seed} "
            f"test accuracy {(actual == predicted).mean():.2%}", flush=True,
        )
        yield predictions


def accuracy_table(predictions, by):
    rows = []
    for keys, group in predictions.groupby(by, sort=False):
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        actual, predicted = group["actual"], group["predicted"]
        correct = actual.eq(predicted)
        row.update(test_examples=len(group), test_accuracy_pct=100 * correct.mean())
        for label, name in enumerate(("down", "neutral", "up")):
            mask = actual.eq(label)
            row[f"{name}_examples"] = int(mask.sum())
            row[f"{name}_accuracy_pct"] = 100 * correct[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def save_report(out, runs):
    if not runs:
        raise ValueError("No evaluable stock/seed test runs.")
    predictions = pd.concat(runs, ignore_index=True)
    if predictions.duplicated(KEY + ["target_date"]).any():
        raise ValueError("Duplicate stock/seed/variant test predictions.")
    predictions.to_csv(out / "test_predictions.csv", index=False, date_format="%Y-%m-%d")
    table = accuracy_table(predictions, ["variant"])
    table.to_csv(out / "accuracy_table.csv", index=False)
    accuracy_table(predictions, KEY).to_csv(out / "accuracy_by_stock_seed_fold.csv", index=False)
    accuracy_table(predictions, ["fold", "variant"]).to_csv(out / "accuracy_by_fold.csv", index=False)
    print(table[["variant", *ACCURACIES, "test_examples"]].to_string(
        index=False, float_format=lambda value: f"{value:.2f}"
    ))
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/e2b_three_emotions"), type=Path)
    args = parser.parse_args(argv)

    tickers, _ = load_universe(args.config)
    settings = {
        "experiment": "three_emotion_comparison",
        "data_sha256": input_fingerprint(args.data),
        "tickers": tickers,
        "seeds": list(SEEDS),
        "retained": RETAINED,
        "train_end": str(sequences.TRAIN_END.date()),
        "val_end": str(sequences.VAL_END.date()),
    }
    initialize_output(args.out, settings)
    frame = pd.read_parquet(args.data)
    runs = []
    for ticker in tickers:
        stock, sigma = sequences.prepare_stock(frame, ticker)
        stock["article_window"] = stock["has_news"].rolling(sequences.SEQUENCE_LENGTH).max().eq(1)
        rows = stock.iloc[sequences.SEQUENCE_LENGTH - 1:]
        test_rows = rows.loc[rows["target_date"].gt(sequences.VAL_END)]
        for variant in (ALL, THREE):
            inputs, features = features_for(stock, variant)
            data = sequences.make_sequences(inputs, features)
            runs.extend(fit_variant(args.out, 0, ticker, variant, data, test_rows, sigma))

    predictions = save_report(args.out, runs)
    validation = (
        predictions.drop_duplicates(KEY)
        .groupby("variant")[["val_correct", "val_examples"]].sum()
    )
    validation["validation_accuracy_pct"] = 100 * validation.val_correct / validation.val_examples
    winner = THREE if validation.loc[THREE, "validation_accuracy_pct"] > validation.loc[
        ALL, "validation_accuracy_pct"
    ] else ALL
    validation["selected"] = validation.index == winner
    validation.to_csv(args.out / "model_selection.csv")
    print(f"Selected on overall validation accuracy: {winner}")
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
