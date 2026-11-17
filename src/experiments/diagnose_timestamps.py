
import pandas as pd

DATA_PATH = "src/data/yahoo_news_cleaned.parquet"


def main():
    df = pd.read_parquet(DATA_PATH)

    print(f"Total articles: {len(df):,}")

    raw_dates = df["date_publish"].astype("string")

    has_timezone = raw_dates.str.contains(
        r"(?:Z|[+-]\d{2}:?\d{2})$",
        regex=True,
        na=False,
    )

    print("\nPublication timestamp formats:")
    print(f"Explicit timezone: {has_timezone.sum():,}")
    print(f"No explicit timezone: {(~has_timezone).sum():,}")

    print("\nExamples without timezone:")
    print(raw_dates[~has_timezone].head(10).to_string(index=False))

    timestamps = pd.to_datetime(
        df["date_publish"],
        utc=True,
        errors="coerce",
    )

    print("\nUnparseable timestamps:", timestamps.isna().sum())

    print("\nPublication hour distribution (assuming UTC):")
    print(
        timestamps.dt.hour
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nPublication year distribution:")
    print(
        timestamps.dt.year
        .value_counts()
        .sort_index()
        .to_string()
    )


if __name__ == "__main__":
    main()
