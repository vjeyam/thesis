import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

if __package__:
    from .universe import DEFAULT_CONFIG, ROOT, load_universe
else:
    from universe import DEFAULT_CONFIG, ROOT, load_universe


START_DATE = "2017-01-01"
END_DATE = "2024-01-01"
OUTPUT_DIR = ROOT / "src/data/sp500_top50/market"


def download_prices(ticker):
    print(f"Downloading {ticker}...", flush=True)
    frame = yf.Ticker(ticker).history(
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        actions=False,
    )
    if frame.empty:
        raise ValueError(f"No market data returned for {ticker}")

    frame = frame.reset_index()
    frame["trading_date"] = pd.to_datetime(frame["Date"]).dt.date
    frame["ticker"] = ticker
    frame = frame.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })
    return frame[[
        "ticker", "trading_date", "open", "high", "low", "close", "volume"
    ]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    tickers, _ = load_universe(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    failures = []
    for ticker in tickers:
        path = args.out / f"{ticker}.parquet"
        if args.resume and path.is_file():
            continue

        try:
            frame = download_prices(ticker)
        except Exception as error:
            failures.append(ticker)
            print(f"{ticker}: {error}", flush=True)
            continue

        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
        print(f"Saved {len(frame):,} rows to {path}", flush=True)

    if failures:
        raise SystemExit(f"Price downloads failed for: {', '.join(failures)}")


if __name__ == "__main__":
    main()