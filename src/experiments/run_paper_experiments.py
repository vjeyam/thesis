"""Compare the existing architectures and ablate dataset-provided emotions."""
import argparse
from pathlib import Path

import pandas as pd

from src.experiments import train_baseline as baseline
from src.experiments import train_transformer as transformer

from src.models.lstm import CryptoTradeLSTM
from src.models.model import PackedMarketNewsTransformer

FEATURES = baseline.PRICE_FEATURES + baseline.NEWS_META + baseline.SENTIMENT_FEATURES
EMOTIONS = baseline.EMOTION_FEATURES
KEY = ["ticker", "architecture", "variant", "seed"]


def variants(stock, experiment):
    yield "all_emotions", stock, FEATURES + EMOTIONS
    if experiment == "e1":
        return
    yield "no_emotion", stock, FEATURES
    for omitted in EMOTIONS:
        remaining = [feature for feature in EMOTIONS if feature != omitted]
        ablated = stock.copy()
        # Re-close the remaining probabilities so their sum does not reveal
        # the omitted score. Keep the same zero encoding for no-news days.
        has_news = ablated["has_news"].eq(1)
        values = ablated.loc[has_news, remaining]
        mass = values.sum(axis=1)
        ablated.loc[has_news, remaining] = values.div(
            mass.where(mass > 0), axis=0
        ).fillna(1 / len(remaining))
        ablated.loc[~has_news, remaining] = 0.0
        yield f"without_{omitted}", ablated, FEATURES + remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["e1", "e2"], required=True)
    parser.add_argument("--architecture", choices=["lstm", "cryptotrade_lstm", "transformer", "market_news_transformer"])
    parser.add_argument("--cryptotrade", action="store_true",
                        help="Use the CryptoTrade LSTM adaptation in E1")
    parser.add_argument("--market-news", action="store_true",
                        help="Compare the two-input Transformer with both E1 baselines")
    parser.add_argument("--data", type=Path,
                        default=Path("src/data/stock_news_merged_title_filtered.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/paper_experiments"))
    args = parser.parse_args()
    if args.experiment == "e2" and not args.architecture:
        parser.error("choose the E2 architecture using E1 validation macro-F1")
    if args.experiment == "e1" and args.architecture:
        parser.error("E1 compares both architectures")

    if args.cryptotrade and args.experiment != "e1":
        parser.error("--cryptotrade is for E1; select the architecture directly for E2")

    if args.market_news and args.experiment != "e1":
        parser.error("--market-news is for E1; select the architecture directly for E2")

    frame = pd.read_parquet(args.data)
    missing = set(FEATURES + EMOTIONS) - set(frame.columns)
    if missing:
        raise SystemExit(f"Required columns missing: {sorted(missing)}")
    # Paths, data fingerprints, and experiment names keep resumed runs separate.
    from hashlib import sha256
    data_id = sha256(args.data.read_bytes()).hexdigest()[:12]
    lstm_name = "cryptotrade_lstm" if args.cryptotrade else "lstm"
    architectures = [args.architecture] if args.architecture else [lstm_name, "transformer"]
    if args.market_news:
        architectures = ["cryptotrade_lstm", "transformer", "market_news_transformer"]
    output = args.out / f"{args.experiment}_{'-'.join(architectures)}_{data_id}.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(output) if output.exists() else pd.DataFrame()
    completed = set(results[KEY].itertuples(index=False, name=None)) if len(results) else set()

    for ticker in baseline.TICKERS:
        stock, sigma = baseline.prepare_stock(frame, ticker)
        for variant, inputs, features in variants(stock, args.experiment):
            data = baseline.make_sequences(inputs, features)
            for architecture in architectures:
                for seed in transformer.SEEDS:
                    key = ticker, architecture, variant, seed
                    if key in completed:
                        continue
                    if architecture in ("lstm", "cryptotrade_lstm"):
                        baseline.set_seed(seed)
                        factory = CryptoTradeLSTM if architecture == "cryptotrade_lstm" else None
                        model, _, _ = baseline.train_model(data, len(features), model_factory=factory)
                    elif architecture == "market_news_transformer":
                        def make_model(input_size, **kwargs):
                            market_size = len(baseline.PRICE_FEATURES)
                            return PackedMarketNewsTransformer(market_size, input_size - market_size)

                        model, _ = transformer.train_transformer(
                            data, len(features), seed, model_factory=make_model
                        )
                    else:
                        model, _ = transformer.train_transformer(data, len(features), seed)
                    row = dict(zip(KEY, key), training_sigma=sigma)
                    for split in ("val", "test"):
                        x, y = data[split]
                        if not len(y):
                            raise ValueError(f"No {split} sequences for {ticker}")
                        actual, predicted = baseline.predict(model, baseline.make_loader(x, y))
                        row.update({f"{split}_{name}": value
                                    for name, value in baseline.evaluate(actual, predicted).items()})
                    results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
                    temporary = output.with_suffix(".tmp")
                    results.to_csv(temporary, index=False)
                    temporary.replace(output)
                    print(f"{key}: val={row['val_macro_f1']:.4f}, test={row['test_macro_f1']:.4f}",
                          flush=True)
    if args.experiment == "e1":
        print(results.groupby("architecture")[["val_macro_f1", "test_macro_f1"]].mean())
    else:
        full = results.loc[results.variant.eq("all_emotions"), ["ticker", "seed", "test_macro_f1"]]
        paired = results.merge(full, on=["ticker", "seed"], suffixes=("", "_full"),
                               validate="many_to_one")
        paired["test_macro_f1_drop"] = paired["test_macro_f1_full"] - paired["test_macro_f1"]
        print(paired.groupby("variant")["test_macro_f1_drop"].mean().sort_values(ascending=False))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
