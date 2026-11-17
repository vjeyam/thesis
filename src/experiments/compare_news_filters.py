from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("results")

ORIGINAL_PATH = RESULTS_DIR / "transformer_unfiltered.csv"
FILTERED_PATH = RESULTS_DIR / "transformer_title_filtered.csv"

METRICS = [
    "macro_f1",
    "balanced_accuracy",
    "avg_movement_recall",
]


def load_results(path, prefix):
    df = pd.read_csv(path)
    
    columns = ["ticker", "model", "seed"] + METRICS
    df = df[columns].copy()
    
    return df.rename(
        columns={
            metric: f"{prefix}_{metric}"
            for metric in METRICS
        }
    )
    
    
def compare_results(original, filtered):
    comparison = original.merge(
        filtered,
        on=["ticker", "model", "seed"],
        how="inner",
        validate="one_to_one",
    )
    
    if len(comparison) != len(original) or len(comparison) != len(filtered):
        raise ValueError("The two runs have different experiment keys.")
    
    for metric in METRICS:
        comparison[f"delta_{metric}"] = (
            comparison[f"filtered_{metric}"]
            - comparison[f"original_{metric}"]
        )
        
    return comparison


def main():
    original = load_results(ORIGINAL_PATH, "original")
    filtered = load_results(FILTERED_PATH, "filtered")
    
    comparison = compare_results(original, filtered)
    
    print("\nPaired macro-F1 differences by seed:")
    print(
        comparison.pivot_table(
            index=["ticker", "model"],
            columns="seed",
            values="delta_macro_f1",
        ).round(4).to_string()
    )

    print("\nMean filtering effect:")
    summary = (
        comparison.groupby(["ticker", "model"])
        .agg(
            mean_f1_change=("delta_macro_f1", "mean"),
            std_f1_change=("delta_macro_f1", "std"),
            improved_seeds=(
                "delta_macro_f1",
                lambda x: int((x > 0).sum())
            ),
        )
        .round(4)
    )

    print(summary.to_string())

    output_path = RESULTS_DIR / "news_filter_comparison.csv"
    comparison.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
