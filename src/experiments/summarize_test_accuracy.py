"""Report pooled E2a accuracy overall and within each actual class."""

import argparse
from pathlib import Path

import pandas as pd


VARIANTS = {
    "market_only": "Historical market only",
    "no_emotion": "Market + sentiment",
    "emotion_only": "Market + emotion",
    "all_emotions": "Market + sentiment + emotion",
}
CLASSES = {"Down": 0, "Neutral": 1, "Up": 2}


def summarize(predictions):
    rows = []
    for variant, name in VARIANTS.items():
        group = predictions.loc[predictions["variant"].eq(variant)]
        if group.empty:
            raise ValueError(f"Missing predictions for {variant}")

        correct = group["actual"].eq(group["predicted"])
        row = {"Model inputs": name, "Overall test accuracy": correct.mean()}

        for label, class_id in CLASSES.items():
            actual_class = group["actual"].eq(class_id)
            row[f"{label} test accuracy"] = correct.loc[actual_class].mean()

        rows.append(row)

    return pd.DataFrame(rows).set_index("Model inputs") * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Path to the E2a test predictions CSV")
    args = parser.parse_args()

    predictions = pd.read_csv(
        args.predictions, usecols=["variant", "actual", "predicted"]
    )
    summary = summarize(predictions)
    output = args.predictions.with_name(args.predictions.stem + "_accuracy_table.csv")
    summary.to_csv(output, float_format="%.4f")

    print(summary.to_string(float_format=lambda value: f"{value:.2f}%", na_rep="n/a"))
    print(f"Saved percentages to {output}")


if __name__ == "__main__":
    main()