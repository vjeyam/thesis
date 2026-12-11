"""
python -m src.experiments.run_emotion_ablation \
  --config config/sp100_train_news_gt5.yaml \
  --data src/data/sp100/stock_news_merged_title_filtered.parquet \
  --baseline results/e2a_sp100_no_metadata/e2a_no_news_metadata_market_news_transformer_6f189d270100_a2e322d5.csv \
  --out results/e2b_emotion_ablation
"""
import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.data.sequences import (
    EMOTION_FEATURES,
    PRICE_FEATURES,
    make_loader,
    make_sequences,
    prepare_stock,
)
from src.data.universe import load_universe
from src.experiments.train import SEEDS, predict, train_transformer
from src.models.model import PackedMarketNewsTransformer


def remove_emotion(stock, omitted):
    remaining = [feature for feature in EMOTION_FEATURES if feature != omitted]
    ablated = stock.copy()

    news = ablated["has_news"].eq(1)
    values = ablated.loc[news, remaining]
    mass = values.sum(axis=1)
    ablated.loc[news, remaining] = values.div(
        mass.where(mass > 0), axis=0
    ).fillna(1 / len(remaining))
    ablated.loc[~news, remaining] = 0.0

    return ablated, PRICE_FEATURES + remaining


def summarize_accuracy(results, baseline):
    matched = results.merge(
        baseline[["test_accuracy"]].rename(columns={"test_accuracy": "full_accuracy"}),
        on=["ticker", "seed"],
        how="left",
        validate="many_to_one",
    )
    if matched[["full_accuracy", "test_accuracy"]].isna().any().any():
        raise ValueError("Every saved run must have a test accuracy and a matching baseline.")

    summary = matched.groupby("omitted_emotion").agg(
        full_test_accuracy_pct=("full_accuracy", "mean"),
        ablated_test_accuracy_pct=("test_accuracy", "mean"),
    )
    summary[["full_test_accuracy_pct", "ablated_test_accuracy_pct"]] *= 100
    full = summary["full_test_accuracy_pct"]
    summary["relative_change_pct"] = (
        (summary["ablated_test_accuracy_pct"] - full) / full.where(full.ne(0)) * 100
    )
    return summary.sort_values("relative_change_pct")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path, help="Saved E2a run metrics CSV")
    parser.add_argument("--out", type=Path, default=Path("results/e2b_emotion_ablation"))
    args = parser.parse_args(argv)

    tickers, _ = load_universe(args.config)
    data_id = sha256(args.data.read_bytes()).hexdigest()[:12]
    cohort_id = sha256(",".join(tickers).encode()).hexdigest()[:8]
    expected = f"e2a_no_news_metadata_market_news_transformer_{data_id}_{cohort_id}"
    if args.baseline.stem != expected:
        parser.error(f"--baseline must use the same data and ordered ticker config ({expected}.csv)")

    baseline = pd.read_csv(args.baseline)
    baseline = baseline.loc[
        baseline["variant"].eq("emotion_only")
        & baseline["architecture"].eq("market_news_transformer")
    ].set_index(["ticker", "seed"], verify_integrity=True)

    expected_pairs = pd.MultiIndex.from_product(
        [tickers, SEEDS], names=["ticker", "seed"]
    )
    if set(baseline.index) != set(expected_pairs) or baseline["test_accuracy"].isna().any():
        parser.error("The baseline must contain all requested market + emotion stock–seed runs.")

    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / f"ablation_{data_id}_{cohort_id}.csv"
    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()

    keys = ["ticker", "seed", "omitted_emotion"]
    if not results.empty and results.duplicated(keys).any():
        parser.error("The saved ablation CSV contains duplicate stock–seed–emotion runs.")
    completed = (
        set(results[keys].itertuples(index=False, name=None))
        if not results.empty
        else set()
    )
    expected_runs = {
        (ticker, seed, emotion)
        for ticker, seed in expected_pairs
        for emotion in EMOTION_FEATURES
    }
    if completed - expected_runs:
        parser.error("The saved ablation CSV contains runs outside the requested experiment.")
    pending_runs = expected_runs - completed
    pending_tickers = {ticker for ticker, _, _ in pending_runs}
    if pending_runs:
        frame = pd.read_parquet(args.data)

    def make_model(input_size, **kwargs):
        market_size = len(PRICE_FEATURES)
        return PackedMarketNewsTransformer(market_size, input_size - market_size)

    for ticker in tickers:
        if ticker not in pending_tickers:
            continue
        stock, sigma = prepare_stock(frame, ticker)
        for omitted in EMOTION_FEATURES:
            pending = [seed for seed in SEEDS if (ticker, seed, omitted) in pending_runs]
            if not pending:
                continue

            ablated, features = remove_emotion(stock, omitted)
            data = make_sequences(ablated, features)
            test_loader = make_loader(*data["test"])

            for seed in pending:
                model, best_epoch = train_transformer(
                    data, len(features), seed, model_factory=make_model
                )
                actual, predicted = predict(model, test_loader)

                row = {
                    "ticker": ticker,
                    "seed": seed,
                    "omitted_emotion": omitted,
                    "best_epoch": best_epoch,
                    "training_sigma": sigma,
                    "test_accuracy": float((actual == predicted).mean()),
                }

                results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
                temporary = results_path.with_suffix(".tmp")
                results.to_csv(temporary, index=False)
                temporary.replace(results_path)
                print(
                    f"{ticker} seed {seed} without {omitted}: "
                    f"test accuracy {row['test_accuracy']:.2%}",
                    flush=True,
                )

    summary = summarize_accuracy(results, baseline)
    summary_path = results_path.with_stem(f"{results_path.stem}_accuracy_summary")
    summary.to_csv(summary_path)
    print(
        summary[["full_test_accuracy_pct", "ablated_test_accuracy_pct", "relative_change_pct"]]
        .to_string(formatters={
            "full_test_accuracy_pct": "{:.2f}%".format,
            "ablated_test_accuracy_pct": "{:.2f}%".format,
            "relative_change_pct": "{:+.2f}%".format,
        })
    )
    print(f"Saved accuracy summary to {summary_path}")


if __name__ == "__main__":
    main()
