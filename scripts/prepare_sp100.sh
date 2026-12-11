#!/usr/bin/env bash
# Rebuild the experiment data from Hugging Face and Yahoo Finance.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python}"
data_dir="src/data/sp100"
universe="config/companies.yaml"
cohort="config/sp100_train_news_gt5.yaml"
merged="$data_dir/stock_news_merged_title_filtered.parquet"
news="$data_dir/yahoo_news_cleaned.parquet"
daily="$data_dir/yahoo_daily_features_title_filtered.parquet"

"$python_bin" - "$universe" "$cohort" "$data_dir" <<'PY'
import sys
from pathlib import Path

import yaml

from src.data.universe import load_universe

universe, cohort, data_dir = map(Path, sys.argv[1:])
for config in (universe, cohort):
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    if settings.get("data_subdir", config.stem) != data_dir.name:
        raise SystemExit(f"{config} must resolve to {data_dir}.")
candidates, _ = load_universe(universe)
tickers, _ = load_universe(cohort)
if not set(tickers).issubset(candidates):
    raise SystemExit("The experiment cohort must be a subset of the candidate universe.")
if (data_dir / "stock_news_merged_title_filtered.parquet").is_file():
    missing = [t for t in tickers if not (data_dir / "market" / f"{t}.parquet").is_file()]
    if missing:
        raise SystemExit(
            f"Merged data exists but market files are missing for {', '.join(missing)}. "
            "Restore the matching snapshot with scripts/restore_sp100_snapshot.sh."
        )
PY

if [[ ! -f "$merged" ]]; then
    if [[ ! -f "$daily" ]]; then
        if [[ ! -f "$news" ]]; then
            "$python_bin" -m src.data.load_yahoo_news --config "$universe" --out "$news"
        fi
        "$python_bin" -m src.data.prepare_features --config "$universe" --title-filter
    fi
    "$python_bin" -m src.data.download_market_data \
        --config "$cohort" --out "$data_dir/market" --resume
    "$python_bin" -m src.data.merge_market_data --config "$cohort" --title-filter
fi

"$python_bin" - "$merged" "$cohort" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.data.universe import load_universe

merged, cohort = map(Path, sys.argv[1:])
tickers, _ = load_universe(cohort)
frame = pd.read_parquet(merged, columns=["ticker", "target_date", "news_count"])
training = frame.loc[pd.to_datetime(frame["target_date"]).le("2021-12-31")]
coverage = training.groupby("ticker")["news_count"].sum().reindex(tickers, fill_value=0)
below_cutoff = coverage[coverage.le(5)]
if not below_cutoff.empty:
    raise SystemExit(f"Rebuilt data does not meet the training-news cutoff for: {', '.join(below_cutoff.index)}")
digest = sha256(merged.read_bytes()).hexdigest()[:12]
print(f"Ready: {merged} ({len(tickers)} stocks, data ID {digest})")
if digest != "6f189d270100":
    print("This is a different snapshot. Run E2a first to generate a matching E2b baseline.")
PY
