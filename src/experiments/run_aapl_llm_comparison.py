"""Compare AAPL sentiment sources on the original Transformer splits."""
import argparse
from pathlib import Path

import pandas as pd

from src.experiments import train_transformer as trainer
from src.experiments.llm_sentiment import LABELS, digest, distribution, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="src/data/stock_news_merged_title_filtered.parquet")
    parser.add_argument("--scores", type=Path, default=Path("results/aapl_llm_2017_2022"))
    args = parser.parse_args()
    folder = args.scores
    articles = read_jsonl(folder / "articles.jsonl")
    predictions = read_jsonl(folder / "predictions.jsonl")
    by_id = {row["article_id"]: row for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {row["article_id"] for row in articles}:
        raise SystemExit("Prediction IDs must match the scoring list exactly, with no duplicates.")
    if len({row["config_hash"] for row in predictions}) != 1:
        raise SystemExit("Predictions must share one scoring configuration.")

    scores = []
    for article in articles:
        article_id = article["article_id"]
        prediction = by_id[article_id]
        if prediction["input_hash"] != digest(dict(title=article["title"], maintext=article["maintext"])):
            raise SystemExit(f"Scored input differs for {article_id}.")
        scores.append(dict(article_id=article_id, **distribution(prediction["scores"])))

    dates = pd.read_csv(folder / "article_trading_dates.csv", dtype={"article_id": str})
    if dates.duplicated(["article_id", "trading_date"]).any() or set(dates.article_id) != set(by_id):
        raise SystemExit("Article-to-date mapping has duplicate or mismatched IDs.")
    daily = dates.merge(pd.DataFrame(scores), on="article_id", validate="many_to_one")
    grouped = daily.groupby("trading_date")
    means = grouped[list(LABELS)].mean()

    stock = pd.read_parquet(args.data)
    stock = stock.loc[stock["ticker"].eq("AAPL")].copy()
    keys = pd.to_datetime(stock["trading_date"]).dt.strftime("%Y-%m-%d")
    scope = keys.between("2017-01-01", "2022-12-31")
    expected = keys.map(grouped.size()).fillna(0)
    if stock.empty or keys.duplicated().any() or set(means.index).difference(keys):
        raise SystemExit("Merged AAPL dates do not match the scoring window.")
    if not stock.loc[scope, "news_count"].eq(expected[scope]).all():
        raise SystemExit("Daily news counts differ. Check the original article filters before training.")

    llm_columns = []
    for label in LABELS:
        column = f"llm_sentiment_{label}"
        stock[column] = keys.map(means[label]).fillna(0.0)
        llm_columns.append(column)
    data_path = folder / "aapl_matched_features.parquet"
    stock.to_parquet(data_path, index=False)
    base = trainer.PRICE_FEATURES + trainer.NEWS_META
    trainer.TICKERS = ["AAPL"]
    trainer.EXPERIMENTS = {
        "volume_only": base,
        "dataset_sentiment": base + trainer.SENTIMENT_FEATURES,
        "llm_sentiment": base + llm_columns,
    }
    print(f"Verified {len(predictions):,} predictions and matched daily news counts.")
    trainer.main(data_path=data_path, results_path=folder / "aapl_transformer_comparison.csv")


if __name__ == "__main__":
    main()
