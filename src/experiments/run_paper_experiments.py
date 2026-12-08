"""Compare the existing architectures and ablate dataset-provided emotions."""

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd
import torch

from src.data.universe import load_universe
from src.experiments import train_baseline as baseline
from src.experiments import train as transformer
from src.models.lstm import CryptoTradeLSTM
from src.models.model import PackedMarketNewsTransformer


FEATURES = baseline.PRICE_FEATURES + baseline.NEWS_META + baseline.SENTIMENT_FEATURES
EMOTIONS = baseline.EMOTION_FEATURES
KEY = ["ticker", "architecture", "variant", "seed"]
SCORE_VARIANTS = ["no_emotion", "emotion_only", "all_emotions"]
NO_METADATA_FEATURES = {
    "market_only": baseline.PRICE_FEATURES,
    "no_emotion": baseline.PRICE_FEATURES + baseline.SENTIMENT_FEATURES,
    "emotion_only": baseline.PRICE_FEATURES + EMOTIONS,
    "all_emotions": baseline.PRICE_FEATURES + baseline.SENTIMENT_FEATURES + EMOTIONS,
}


NEWS_ONLY_FEATURES = {
    "sentiment_only": baseline.SENTIMENT_FEATURES,
    "emotion_only_no_market": EMOTIONS,
    "sentiment_emotion_only": baseline.SENTIMENT_FEATURES + EMOTIONS,
}


def save_checkpoint(path, model, metadata, epoch, val_f1):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            **metadata,
            "state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "epoch": epoch,
            "val_macro_f1": float(val_f1),
        },
        temporary,
    )
    temporary.replace(path)


def variants(stock, experiment, *, no_news_metadata=False, include_news_only=False):
    if no_news_metadata:
        for name, features in NO_METADATA_FEATURES.items():
            yield name, stock, features
        if include_news_only:
            for name, features in NEWS_ONLY_FEATURES.items():
                yield name, stock, features
        return

    yield "all_emotions", stock, FEATURES + EMOTIONS
    if experiment == "e1":
        return

    yield "no_emotion", stock, FEATURES
    if experiment == "e2a":
        yield "emotion_only", stock, baseline.PRICE_FEATURES + baseline.NEWS_META + EMOTIONS
        yield "market_only", stock, baseline.PRICE_FEATURES
        yield "news_metadata_only", stock, baseline.PRICE_FEATURES + baseline.NEWS_META
        return

    for omitted in EMOTIONS:
        remaining = [feature for feature in EMOTIONS if feature != omitted]
        ablated = stock.copy()

        # Renormalize the retained scores and preserve zeros on no-news days.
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
    parser.add_argument("--experiment", choices=["e1", "e2", "e2a"], required=True)
    parser.add_argument(
        "--architecture",
        choices=["lstm", "cryptotrade_lstm", "transformer", "market_news_transformer"],
    )
    parser.add_argument(
        "--cryptotrade",
        action="store_true",
        help="Use the CryptoTrade LSTM adaptation in E1",
    )
    parser.add_argument(
        "--market-news",
        action="store_true",
        help="Compare the two-input Transformer with both E1 baselines",
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--no-news-metadata", action="store_true")
    parser.add_argument(
        "--score-variants-only",
        action="store_true",
        help="In E2a, compare the three score variants for stocks with training news",
    )
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save each E2a model selected by validation macro-F1 as a .pt file",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="EPOCHS",
        help="Also save snapshots at this interval during training",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("src/data/stock_news_merged_title_filtered.parquet"),
    )
    parser.add_argument("--out", type=Path, default=Path("results/paper_experiments"))
    parser.add_argument("--include-news-only", action="store_true")
    args = parser.parse_args()
    if args.include_news_only and not args.no_news_metadata:
        parser.error("--include-news-only requires --no-news-metadata")
    if args.no_news_metadata and (args.experiment != "e2a" or args.score_variants_only):
        parser.error("--no-news-metadata requires E2a without --score-variants-only")

    if args.score_variants_only and args.experiment != "e2a":
        parser.error("--score-variants-only requires --experiment e2a")
    if args.save_checkpoints and args.experiment != "e2a":
        parser.error("--save-checkpoints requires --experiment e2a")
    if args.checkpoint_every < 0 or (args.checkpoint_every and not args.save_checkpoints):
        parser.error("--checkpoint-every must be nonnegative and requires --save-checkpoints")
    if args.experiment == "e2" and not args.architecture:
        parser.error("choose the E2 architecture using E1 validation macro-F1")
    if args.experiment == "e1" and args.architecture:
        parser.error("E1 compares both architectures")
    if args.cryptotrade and args.experiment != "e1":
        parser.error("--cryptotrade is for E1; select the architecture directly for E2")
    if args.market_news and args.experiment != "e1":
        parser.error("--market-news is for E1; select the architecture directly for E2")

    if args.experiment == "e2a":
        if args.architecture not in (None, "market_news_transformer"):
            parser.error("E2a uses the Market–News Transformer")
        args.architecture = "market_news_transformer"

    frame = pd.read_parquet(args.data)
    tickers = baseline.TICKERS
    if args.config is not None:
        tickers, _ = load_universe(args.config)

    missing_tickers = set(tickers) - set(frame["ticker"])
    if missing_tickers:
        parser.error(f"Missing tickers in the merged data: {', '.join(sorted(missing_tickers))}")

    frame = frame.loc[frame["ticker"].isin(tickers)].copy()
    missing = set(FEATURES + EMOTIONS) - set(frame.columns)
    if missing:
        raise SystemExit(f"Required columns missing: {sorted(missing)}")

    # Data fingerprints and experiment names keep resumed runs separate.
    data_id = sha256(args.data.read_bytes()).hexdigest()[:12]
    lstm_name = "cryptotrade_lstm" if args.cryptotrade else "lstm"
    architectures = [args.architecture] if args.architecture else [lstm_name, "transformer"]
    if args.market_news:
        architectures = ["cryptotrade_lstm", "transformer", "market_news_transformer"]

    experiment_name = "e2a_scores" if args.score_variants_only else args.experiment
    if args.no_news_metadata:
        experiment_name = "e2a_no_news_metadata"
    output = args.out / f"{experiment_name}_{'-'.join(architectures)}_{data_id}.csv"
    if args.config is not None:
        universe_id = sha256(",".join(tickers).encode()).hexdigest()[:8]
        output = output.with_stem(f"{output.stem}_{universe_id}")

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.out / "checkpoints" / output.stem
    if args.checkpoint_every:
        checkpoint_dir /= f"every_{args.checkpoint_every}"
    if args.save_checkpoints:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    target_dates = pd.to_datetime(frame["target_date"])
    split = pd.Series("test", index=frame.index)
    split.loc[target_dates.le(baseline.VAL_END)] = "val"
    split.loc[target_dates.le(baseline.TRAIN_END)] = "train"

    coverage = (
        frame.assign(split=split)
        .groupby(["ticker", "split"])
        .agg(
            market_rows=("has_news", "size"),
            rows_with_news=("has_news", "sum"),
            article_mentions=("news_count", "sum"),
        )
        .reindex(
            pd.MultiIndex.from_product(
                [tickers, ["train", "val", "test"]],
                names=["ticker", "split"],
            ),
            fill_value=0,
        )
    )
    coverage_path = args.out / f"{experiment_name}_news_coverage_{data_id}.csv"
    if args.config is not None:
        coverage_path = coverage_path.with_stem(f"{coverage_path.stem}_{universe_id}")
    coverage.to_csv(coverage_path)
    print(f"Saved coverage by ticker and split to {coverage_path}", flush=True)

    if args.score_variants_only:
        training_news = coverage.xs("train", level="split")["rows_with_news"]
        excluded = [ticker for ticker in tickers if training_news[ticker] == 0]
        tickers = [ticker for ticker in tickers if training_news[ticker] > 0]
        if not tickers:
            parser.error("No configured tickers have retained training-period news")
        print(
            f"Running {len(tickers)} stocks with training news. "
            f"Excluded: {', '.join(excluded) or 'none'}",
            flush=True,
        )

    prediction_path = output.with_stem(f"{output.stem}_test_predictions")
    predictions = (
        pd.read_csv(
            prediction_path,
            parse_dates=["trading_date", "target_date"],
            date_format="ISO8601",
        )
        if prediction_path.exists()
        else pd.DataFrame()
    )
    has_news = coverage["rows_with_news"].groupby(level="ticker").sum().gt(0)
    results = pd.read_csv(output) if output.exists() else pd.DataFrame()
    completed = set(results[KEY].itertuples(index=False, name=None)) if len(results) else set()

    for ticker in tickers:
        stock, sigma = baseline.prepare_stock(frame, ticker)
        if args.experiment == "e2a":
            prediction_rows = stock.assign(
                window_has_news=stock["has_news"].rolling(baseline.SEQUENCE_LENGTH).max()
            ).iloc[baseline.SEQUENCE_LENGTH - 1:]
            test_rows = prediction_rows.loc[
                pd.to_datetime(prediction_rows["target_date"]).gt(baseline.VAL_END)
            ]

        for variant, inputs, features in variants(
            stock, args.experiment, no_news_metadata=args.no_news_metadata,
            include_news_only=args.include_news_only,
        ):
            if args.score_variants_only and variant not in SCORE_VARIANTS:
                continue
            market_size = 0 if variant in NEWS_ONLY_FEATURES else len(baseline.PRICE_FEATURES)
            if args.save_checkpoints:
                data, scaler = baseline.make_sequences(inputs, features, return_scaler=True)
            else:
                data = baseline.make_sequences(inputs, features)

            empty_splits = [
                split for split in ("train", "val", "test") if not len(data[split][1])
            ]
            if empty_splits:
                raise ValueError(f"No sequences for {ticker} in: {', '.join(empty_splits)}")

            for architecture in architectures:
                for seed in transformer.SEEDS:
                    key = ticker, architecture, variant, seed
                    checkpoint = checkpoint_dir / f"{ticker}_{variant}_seed{seed}.pt"
                    if key in completed and (not args.save_checkpoints or checkpoint.is_file()):
                        continue

                    if args.save_checkpoints:
                        metadata = {
                            **dict(zip(KEY, key)),
                            "features": list(features),
                            "market_size": market_size,
                            "news_size": len(features) - market_size,
                            "sequence_length": baseline.SEQUENCE_LENGTH,
                            "class_names": list(baseline.CLASS_NAMES),
                            "scaler_mean": scaler.mean_.tolist(),
                            "scaler_scale": scaler.scale_.tolist(),
                            "training_sigma": float(sigma),
                            "train_end": str(baseline.TRAIN_END.date()),
                            "val_end": str(baseline.VAL_END.date()),
                            "data_sha256_prefix": data_id,
                        }

                    def save_epoch(model, epoch, val_f1):
                        if epoch % args.checkpoint_every == 0:
                            path = checkpoint.with_stem(f"{checkpoint.stem}_epoch{epoch:03d}")
                            save_checkpoint(path, model, metadata, epoch, val_f1)

                    if architecture in ("lstm", "cryptotrade_lstm"):
                        baseline.set_seed(seed)
                        factory = CryptoTradeLSTM if architecture == "cryptotrade_lstm" else None
                        model, _, _ = baseline.train_model(data, len(features), model_factory=factory)
                    elif architecture == "market_news_transformer":
                        def make_model(input_size, **kwargs):
                            return PackedMarketNewsTransformer(market_size, input_size - market_size)

                        model, best_epoch = transformer.train_transformer(
                            data,
                            len(features),
                            seed,
                            model_factory=make_model,
                            on_epoch_end=save_epoch if args.checkpoint_every else None,
                        )
                    else:
                        model, _ = transformer.train_transformer(data, len(features), seed)

                    row = dict(zip(KEY, key), training_sigma=sigma)
                    for split in ("val", "test"):
                        x, y = data[split]
                        if not len(y):
                            raise ValueError(f"No {split} sequences for {ticker}")
                        actual, predicted = baseline.predict(model, baseline.make_loader(x, y))
                        row.update({
                            f"{split}_{name}": value
                            for name, value in baseline.evaluate(actual, predicted).items()
                        })

                        if args.experiment == "e2a" and split == "test":
                            if list(actual) != test_rows["label"].tolist():
                                raise ValueError(f"Test labels do not align with dates for {ticker}")

                            dated = test_rows[[
                                "trading_date", "target_date", "has_news",
                                "news_count", "window_has_news",
                            ]].assign(**dict(zip(KEY, key)), actual=actual, predicted=predicted)
                            predictions = pd.concat([predictions, dated], ignore_index=True)
                            predictions = predictions.drop_duplicates(
                                KEY + ["target_date"], keep="last"
                            )
                            temporary = prediction_path.with_suffix(".tmp")
                            predictions.to_csv(temporary, index=False, date_format="%Y-%m-%d")
                            temporary.replace(prediction_path)

                    if args.save_checkpoints:
                        save_checkpoint(
                            checkpoint,
                            model,
                            {**metadata, "best_epoch": best_epoch},
                            best_epoch,
                            row["val_macro_f1"],
                        )
                    if key in completed:
                        results = results.loc[
                            ~results[KEY].eq(pd.Series(dict(zip(KEY, key)))).all(axis=1)
                        ]
                    results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
                    temporary = output.with_suffix(".tmp")
                    results.to_csv(temporary, index=False)
                    temporary.replace(output)
                    print(
                        f"{key}: val={row['val_macro_f1']:.4f}, test={row['test_macro_f1']:.4f}",
                        flush=True,
                    )

    if args.experiment == "e1":
        metrics = ["val_macro_f1", "test_macro_f1"]
        ticker_scores = results.groupby(["ticker", "architecture"])[metrics].mean()

        print("\nMean macro-F1 across companies:")
        print(ticker_scores.groupby(level="architecture").mean())

        by_coverage = ticker_scores.reset_index()
        by_coverage["retained_news"] = by_coverage["ticker"].map(has_news)
        print("\nMean macro-F1 by whether a company had any retained news:")
        print(by_coverage.groupby(["retained_news", "architecture"])[metrics].mean())

    elif args.experiment == "e2a":
        metrics = ["val_macro_f1", "test_macro_f1"]
        variant_order = SCORE_VARIANTS if args.score_variants_only else [
            "market_only", "news_metadata_only", *SCORE_VARIANTS
        ]
        if args.no_news_metadata:
            variant_order = list(NO_METADATA_FEATURES)
        if args.include_news_only:
            variant_order += list(NEWS_ONLY_FEATURES)
        scores = results.groupby(["ticker", "variant"])[metrics].mean()
        print("\nMean macro-F1 across seeds for each ticker:")
        print(scores.unstack("variant").reindex(columns=pd.MultiIndex.from_product(
            [metrics, variant_order], names=[None, "variant"]
        )).to_string(float_format="{:.4f}".format))
        print("\nMean macro-F1 across tickers and seeds:")
        print(scores.groupby("variant").mean().reindex(variant_order)
              .to_string(float_format="{:.4f}".format))
        if prediction_path.exists():
            print(f"Saved dated test predictions for runs evaluated with this runner to {prediction_path}")

    else:
        full = results.loc[
            results.variant.eq("all_emotions"), ["ticker", "seed", "test_macro_f1"]
        ]
        paired = results.merge(
            full, on=["ticker", "seed"], suffixes=("", "_full"), validate="many_to_one"
        )
        paired["test_macro_f1_drop"] = paired["test_macro_f1_full"] - paired["test_macro_f1"]
        print(paired.groupby("variant")["test_macro_f1_drop"].mean().sort_values(ascending=False))

    print(f"Saved results to {output}")
    if args.save_checkpoints:
        print(f"Saved model checkpoints to {checkpoint_dir}")


if __name__ == "__main__":
    main()