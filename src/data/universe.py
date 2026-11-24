import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/sp500_top50.yaml"


def normalize_symbol(value):
    if not isinstance(value, str):
        return ""
    return value.strip().upper().replace(".", "-").replace("/", "-")


def load_universe(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    tickers = config["tickers"]
    if (
        not isinstance(tickers, list)
        or not tickers
        or any(
            not isinstance(ticker, str)
            or not re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)?", ticker)
            for ticker in tickers
        )
        or len(tickers) != len(set(tickers))
    ):
        raise ValueError(f"{path}: tickers must be a non-empty list of unique Yahoo Finance symbols")

    news_symbols = {ticker: ticker for ticker in tickers}
    for ticker, aliases in config.get("news_aliases", {}).items():
        if ticker not in news_symbols or not isinstance(aliases, list):
            raise ValueError(f"{path}: news aliases must be lists keyed by configured tickers")
        for alias in aliases:
            symbol = normalize_symbol(alias)
            if not symbol or news_symbols.setdefault(symbol, ticker) != ticker:
                raise ValueError(f"{path}: invalid or ambiguous news alias {alias!r}")

    return tickers, news_symbols