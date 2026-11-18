"""Build AAPL scoring inputs for the historical title-filtered experiment."""
import argparse
from pathlib import Path
import sys

import pandas as pd
import pandas_market_calendars as mcal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from prepare_features import INPUT_PATH, is_title_relevant, remove_midnight_articles
from llm_sentiment import PROMPT, digest, distribution, read_jsonl, write_jsonl

MODEL = "gpt-4.1-mini-2025-04-14"
PILOT = Path("results/llm_sentiment_pilot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-midnight", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/aapl_llm_2017_2022"))
    args = parser.parse_args()

    news = pd.read_parquet(INPUT_PATH, columns=[
        "article_id", "title", "maintext", "date_publish", "mentioned_companies",
    ])
    news["date_publish"] = pd.to_datetime(news["date_publish"], utc=True, errors="coerce")
    news = news.dropna(subset=["date_publish"])
    if args.exclude_midnight:
        news = remove_midnight_articles(news)
    news = news.explode("mentioned_companies")
    news = news.loc[news["mentioned_companies"].eq("AAPL") &
                    news["title"].map(lambda title: is_title_relevant(title, "AAPL"))]
    schedule = mcal.get_calendar("NYSE").schedule("2017-01-01", "2022-12-31")
    sessions = pd.DataFrame({
        "trading_date": schedule.index.strftime("%Y-%m-%d"),
        "market_close": pd.to_datetime(schedule["market_close"], utc=True).array,
    })
    assigned = pd.merge_asof(
        news.sort_values("date_publish"), sessions, left_on="date_publish",
        right_on="market_close", direction="forward",
    ).dropna(subset=["trading_date"])
    assigned = assigned.drop_duplicates(["article_id", "trading_date"])
    if assigned.empty:
        raise SystemExit("No matching AAPL articles.")
    invalid = assigned["article_id"].isna() | ~assigned["maintext"].map(
        lambda body: isinstance(body, str) and bool(body.strip())
    )
    if invalid.any():
        raise SystemExit(f"{invalid.sum()} eligible rows lack a usable ID or body. Inspect before scoring.")

    inputs, dates = {}, []
    for row in assigned.itertuples(index=False):
        article = dict(article_id=row.article_id, title=row.title, maintext=row.maintext)
        if inputs.setdefault(row.article_id, article) != article:
            raise SystemExit(f"Conflicting inputs for article {row.article_id}.")
        dates.append(dict(article_id=row.article_id, trading_date=row.trading_date))

    reuse = {}
    for split in ("development", "evaluation"):
        path = PILOT / f"{split}_predictions.jsonl"
        if not path.exists():
            continue
        for saved in read_jsonl(path):
            article_id = saved["article_id"]
            article = inputs.get(article_id)
            if article is None or saved["config"]["model"] != MODEL or saved["config"]["prompt"] != PROMPT:
                continue
            if saved["input_hash"] == digest(dict(title=article["title"], maintext=article["maintext"])):
                distribution(saved["scores"])
                reuse[article_id] = saved
    if len({row["config_hash"] for row in reuse.values()}) > 1:
        raise SystemExit("Matching pilot predictions use multiple schemas. Inspect before combining.")

    args.out.mkdir(parents=True)
    write_jsonl(args.out / "articles.jsonl", inputs.values())
    write_jsonl(args.out / "predictions.jsonl", reuse.values())
    pd.DataFrame(dates).to_csv(args.out / "article_trading_dates.csv", index=False)
    train = assigned.loc[assigned["trading_date"] < "2022-01-01"]
    validation = assigned.loc[assigned["trading_date"] >= "2022-01-01"]
    for label, rows in (("Training 2017–2021", train), ("Validation 2022", validation)):
        print(f"{label}: {len(rows):,} article-day rows across {rows.trading_date.nunique():,} news days")
    missing = len(inputs) - len(reuse)
    print(f"Unique articles: {len(inputs):,} | Reused: {len(reuse):,} | New calls: {missing:,}")
    print(f"Estimated new scoring cost at $0.17 per 200 articles: ${missing * 0.17 / 200:.2f}")
    print(f"Saved inputs and pilot matches to {args.out}. No API calls made.")


if __name__ == "__main__":
    main()
