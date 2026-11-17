from pathlib import Path

import pandas as pd

DATA_DIR = Path("src/data")

DATASETS = {
    "original": "yahoo_daily_features.parquet",
    "title_filtered": "yahoo_daily_features_title_filtered.parquet",
    "title_no_midnight": (
        "yahoo_daily_features_title_filtered_no_midnight.parquet"
    ),
}


def summarize_coverage(df, dataset_name):
    df = df.copy()

    df["year"] = pd.to_datetime(
        df["trading_date"]
    ).dt.year

    summary = (
        df.groupby(["ticker", "year"])
        .agg(
            trading_days=("trading_date", "size"),
            days_with_news=("has_news", "sum"),
            total_articles=("news_count", "sum"),
        )
        .reset_index()
    )

    summary["coverage_pct"] = (
        summary["days_with_news"]
        / summary["trading_days"]
        * 100
    ).round(2)

    summary["dataset"] = dataset_name

    return summary


def main():
    summaries = []

    for dataset_name, filename in DATASETS.items():
        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        df = pd.read_parquet(path)

        summary = summarize_coverage(
            df, dataset_name
        )

        summaries.append(summary)

    results = pd.concat(
        summaries,
        ignore_index=True
    )

    print("\n===== YEARLY NEWS COVERAGE =====")

    for ticker in ["AAPL", "AMZN", "TSLA"]:
        stock = results[
            results["ticker"] == ticker
        ]

        print(f"\n{'=' * 40}")
        print(ticker)

        pivot = stock.pivot(
            index="year",
            columns="dataset",
            values="coverage_pct",
        )

        print("\nPercentage of trading days with news:")
        print(pivot.round(2).to_string())

        article_pivot = stock.pivot(
            index="year",
            columns="dataset",
            values="total_articles",
        )

        print("\nTotal articles:")
        print(article_pivot.to_string())

    output_path = Path(
        "results/yearly_news_coverage.csv"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
