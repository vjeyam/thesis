
import pandas as pd
from datasets import load_dataset


def has_explicit_timezone(value):
    """Check whether an original timestamp has a timezone suffix."""
    if not isinstance(value, str):
        return False

    return bool(
        pd.Series([value]).str.contains(
            r"(?:Z|[+-]\d{2}:?\d{2})$",
            regex=True,
            na=False,
        ).iloc[0]
    )


def main():
    raw = load_dataset(
        "MannSingh/financial-news-theme-kg",
        "corpus",
        split="train",
    )

    df = raw.to_pandas()

    print(f"Total raw articles: {len(df):,}")

    dates = df["date_publish"]

    with_timezone = dates.apply(has_explicit_timezone)

    print("\nPublication timestamp formats:")
    print(f"Explicit timezone: {with_timezone.sum():,}")
    print(f"No explicit timezone: {(~with_timezone).sum():,}")

    print("\nRaw timestamp examples:")
    print(dates.head(10).to_string(index=False))

    print("\nExamples with explicit timezones:")
    print(
        dates[with_timezone]
        .head(5)
        .to_string(index=False)
    )

    timestamps = pd.to_datetime(
        dates,
        utc=True,
        errors="coerce",
    )

    print("\nUnparseable timestamps:")
    print(timestamps.isna().sum())

    midnight_mask = (
        (timestamps.dt.hour == 0)
        & (timestamps.dt.minute == 0)
        & (timestamps.dt.second == 0)
    )

    print("\nArticles timestamped exactly at midnight:")
    print(f"Count: {midnight_mask.sum():,}")
    print(f"Percentage: {midnight_mask.mean() * 100:.2f}%")

    df["publication_year"] = timestamps.dt.year
    df["midnight_timestamp"] = midnight_mask

    midnight_by_year = (
        df.groupby("publication_year")["midnight_timestamp"]
        .agg(
            midnight_count="sum",
            total_articles="count",
            midnight_fraction="mean",
        )
    )

    midnight_by_year["midnight_percentage"] = (
        midnight_by_year["midnight_fraction"] * 100
    ).round(2)

    print("\nMidnight timestamp counts by year:")
    print(
        midnight_by_year[
            [
                "midnight_count",
                "total_articles",
                "midnight_percentage",
            ]
        ].to_string()
    )

    print("\nSample articles timestamped at midnight:")

    midnight_articles = df.loc[
        midnight_mask,
        ["date_publish", "title", "url"],
    ]

    if midnight_articles.empty:
        print("No midnight timestamps found.")
    else:
        print(
            midnight_articles.head(10).to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
