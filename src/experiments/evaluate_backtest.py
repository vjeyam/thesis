"""Evaluate dated E2a predictions on a next-session open-to-close strategy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import evaluate

KEY = ["ticker", "architecture", "variant", "seed"]
DATES = ["trading_date", "target_date"]


def performance(daily):
    volatility = daily.std(ddof=1) if len(daily) > 1 else 0.0
    return {
        "cumulative_return": float((1 + daily).prod() - 1),
        "annualized_sharpe": (
            float(np.sqrt(252) * daily.mean() / volatility)
            if volatility > 0
            else np.nan
        ),
    }


def read_sessions(market_dir, ticker):
    prices = pd.read_parquet(
        market_dir / f"{ticker}.parquet",
        columns=["trading_date", "open", "close"],
    )
    prices["trading_date"] = pd.to_datetime(prices["trading_date"])
    if prices["trading_date"].isna().any() or prices["trading_date"].duplicated().any():
        raise ValueError(f"Invalid or duplicate market dates for {ticker}")

    prices = prices.sort_values("trading_date")
    return pd.DataFrame({
        "ticker": ticker,
        "trading_date": prices["trading_date"],
        "target_date": prices["trading_date"].shift(-1),
        "target_open": prices["open"].shift(-1),
        "target_close": prices["close"].shift(-1),
    }).dropna(subset=["target_date"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument(
        "--market-dir", type=Path, default=Path("src/data/sp500_top50/market")
    )
    parser.add_argument(
        "--cost-bps", type=float, required=True, help="Transaction cost in bps per side"
    )
    parser.add_argument("--out", type=Path, default=Path("results/e2a_backtest"))
    args = parser.parse_args()

    if not np.isfinite(args.cost_bps) or not 0 <= args.cost_bps < 10000:
        parser.error("--cost-bps must be finite and in [0, 10000)")

    predictions = pd.read_csv(args.predictions)
    for col in DATES:
        predictions[col] = pd.to_datetime(predictions[col], format="ISO8601")

    if predictions.empty or predictions.duplicated(KEY + ["target_date"]).any():
        raise ValueError("Predictions must be nonempty and unique by run and target date")
    if not predictions[["actual", "predicted"]].isin([0, 1, 2]).all().all():
        raise ValueError("Predictions and labels must use class IDs 0, 1, and 2")

    sessions = pd.concat([
        read_sessions(args.market_dir, ticker)
        for ticker in predictions.ticker.unique()
    ])
    dated = predictions.merge(
        sessions, on=["ticker", *DATES], how="left", validate="many_to_one"
    )
    prices = dated[["target_open", "target_close"]]
    if not np.isfinite(prices.to_numpy()).all() or not prices.gt(0).all().all():
        raise ValueError(
            "Every prediction must match valid open/close prices for its next market session"
        )

    # Buy at the target open on an increase prediction and exit at the target close.
    # Apply the per-side cost to each trade. Other signals hold cash.
    cost = args.cost_bps / 10000
    dated["long"] = dated.predicted.eq(2)
    dated["always_long_return"] = (
        (dated.target_close / dated.target_open) * (1 - cost) / (1 + cost) - 1
    )
    dated["strategy_return"] = dated["always_long_return"].where(dated["long"], 0.0)

    metrics = pd.DataFrame([
        {
            **dict(zip(KEY, key)),
            **evaluate(rows.actual, rows.predicted),
            "sessions": len(rows),
            "trade_count": int(rows["long"].sum()),
            **performance(rows["strategy_return"]),
            **{
                f"always_long_{name}": value
                for name, value in performance(rows["always_long_return"]).items()
            },
        }
        for key, rows in dated.groupby(KEY)
    ])

    args.out.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(args.out / "metrics_by_stock_seed.csv", index=False)
    dated.sort_values(KEY + ["target_date"]).to_csv(
        args.out / "daily_returns.csv", index=False, date_format="%Y-%m-%d"
    )

    columns = [
        "macro_f1",
        "avg_movement_recall",
        "accuracy",
        "cumulative_return",
        "annualized_sharpe",
        "always_long_cumulative_return",
        "always_long_annualized_sharpe",
    ]
    grouped = metrics.groupby(["architecture", "variant"])
    summary = grouped[columns].mean()
    summary["runs"] = grouped.size()
    summary["defined_sharpe_runs"] = grouped["annualized_sharpe"].count()
    summary.to_csv(args.out / "mean_metrics.csv")

    print(f"Next-open to next-close, long or cash, {args.cost_bps:g} bps per side")
    print(summary.to_string(float_format="{:.4f}".format))
    print(f"Saved per-run metrics, mean metrics, and daily returns to {args.out}")


if __name__ == "__main__":
    main()