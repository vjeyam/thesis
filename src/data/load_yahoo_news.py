import json
import pandas as pd
from datasets import load_dataset


ds = load_dataset(
    "MannSingh/financial-news-theme-kg",
    "corpus",
    split="train"
)

df = ds.to_pandas()
print(f"Total articles: {len(df):,}")\

columns = [
    "article_id",
    "date_publish",
    "title",
    "maintext",
    "mentioned_companies",
    "sentiment",
    "emotion",
]
df = df[columns].copy()

df["date_publish"] = pd.to_datetime(
    df["date_publish"],
    utc=True,
    errors="coerce"
)


def parse_json(value, default):
    if isinstance(value, (dict, list)):
        return value

    if not isinstance(value, str) or not value.strip():
        return default

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


df["mentioned_companies"] = df["mentioned_companies"].apply(
    lambda x: parse_json(x, [])
)

df["sentiment"] = df["sentiment"].apply(
    lambda x: parse_json(x, {})
)

df["emotion"] = df["emotion"].apply(
    lambda x: parse_json(x, {})
)

sentiment_columns = [
    "negative",
    "neutral",
    "positive"
]

emotion_columns = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "sadness",
    "surprise",
    "neutral"
]

for label in sentiment_columns:
    df[f"sentiment_{label}"] = df["sentiment"].apply(
        lambda x: x.get(label, float("nan"))
    )

for label in emotion_columns:
    df[f"emotion_{label}"] = df["emotion"].apply(
        lambda x: x.get(label, float("nan"))
    )

tickers = ["AAPL", "AMZN", "TSLA"]
print("\nStock article coverage:")

for ticker in tickers:
    stock_df = df[
        df["mentioned_companies"].apply(
            lambda companies: ticker in companies
        )
    ]

    print(f"\n{ticker}")
    print(f"  Articles: {len(stock_df):,}")
    print(f"  Earliest: {stock_df['date_publish'].min()}")
    print(f"  Latest:   {stock_df['date_publish'].max()}")
    print(
        f"  Unique publication dates: "
        f"{stock_df['date_publish'].dt.date.nunique()}"
    )

df.to_parquet(
    "src/data/yahoo_news_cleaned.parquet",
    index=False
)
print("\nCleaned dataset saved successfully!")
