from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["AAPL", "AMZN", "TSLA"]

START_DATE = "2017-01-01"
END_DATE = "2024-01-01"

OUTPUT_DIR = Path("src/data/market")


def download_prices(ticker):
    print(f"Downloading {ticker}...")
    
    stock = yf.Ticker(ticker)
    
    df = stock.history(
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        actions=False,
    )
    
    if df.empty:
        raise ValueError(
            f"No market data returned for {ticker}"
        )

    df = df.reset_index()

    df["trading_date"] = pd.to_datetime(
        df["Date"]
    ).dt.date

    df["ticker"] = ticker

    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    df = df[[
        "ticker",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]]

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for ticker in TICKERS:
        df = download_prices(ticker)

        path = OUTPUT_DIR / f"{ticker}.parquet"

        df.to_parquet(path, index=False)

        print(
            f"Saved {len(df):,} rows to {path}"
        )


if __name__ == "__main__":
    main()
