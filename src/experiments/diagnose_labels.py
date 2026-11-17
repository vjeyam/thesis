import pandas as pd
import numpy as np

DATA_PATH = "src/data/stock_news_merged.parquet"

df = pd.read_parquet(DATA_PATH)
df["trading_date"] = pd.to_datetime(df["trading_date"])

for ticker in ["AAPL", "AMZN", "TSLA"]:
    stock = df[df["ticker"] == ticker].copy()
    stock = stock.sort_values("trading_date")
    
    # Same training period used by the LSTM
    train = stock[
        stock["trading_date"] < "2021-12-31"
    ]
    
    sigma = train["next_day_return"].std()
    
    stock["movement"] = np.select(
        [
            stock["next_day_return"] < -sigma,
            stock["next_day_return"] > sigma,
        ],
        ["Decrease", "Increase"],
        default="Stable",
    )
    
    print(f"\n{'=' * 40}")
    print(f"{ticker} | Training sigma: {sigma:.4f}%")
    
    for name, start, end in [
        ("TRAIN", "2017-01-01", "2022-01-01"),
        ("VALIDATION", "2022-01-01", "2023-01-01"),
        ("TEST", "2023-01-01", "2024-01-01"),
    ]:
        part = stock[
            (stock["trading_date"] >= start)
            & (stock["trading_date"] < end)
        ]

        print(f"\n{name} ({len(part)} samples)")

        counts = part["movement"].value_counts().reindex(
            ["Decrease", "Stable", "Increase"],
            fill_value=0,
        )

        percentages = counts / len(part) * 100

        print(pd.DataFrame({
            "Count": counts,
            "Percent": percentages.round(2),
        }))