import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import confusion_matrix, f1_score

from src.models.attention_transformer import AttentionTransformer

from src.experiments.train_baseline import (
    DATA_PATH,
    TICKERS,
    PRICE_FEATURES,
    NEWS_META,
    SENTIMENT_FEATURES,
    DEVICE,
    prepare_stock,
    make_sequences,
    make_loader,
    predict,
    evaluate,
    set_seed,
)

RESULTS_PATH = Path(
    "results/transformer_sentiment_validation.csv"
)

EXPERIMENTS = {
    "T0_price": PRICE_FEATURES,
    "T0b_volume": PRICE_FEATURES + NEWS_META,
    "T1_sentiment": (
        PRICE_FEATURES + NEWS_META + SENTIMENT_FEATURES
    ),
}

SEEDS = [42, 123, 456]

EPOCHS = 50
PATIENCE = 8
LEARNING_RATE = 0.0003


def train_transformer(data, input_size, seed):
    set_seed(seed)
    
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    
    train_loader = make_loader(
        X_train, y_train, shuffle=True
    )
    val_loader = make_loader(X_val, y_val)
    
    model = AttentionTransformer(
        input_size=input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.2,
    ).to(DEVICE)
    
    # Moderate class weighting, computed using training samples only
    counts = np.bincount(y_train, minlength=3)
    
    if np.any(counts == 0):
        raise ValueError(
            f"Missing training class: {counts}"
        )
        
    weights = np.sqrt(
        len(y_train) / (3.0 * counts)
    )
    
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE,
        )
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )
    
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        model.train()
        
        for X, y in train_loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)
            
            optimizer.zero_grad()
            
            logits = model(X)
            loss = criterion(logits, y)
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            
            optimizer.step()
        
        y_true, y_pred = predict(model, val_loader)
        
        val_f1 = f1_score(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
        
        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_state = copy.deepcopy(
                model.state_dict()
            )
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= PATIENCE:
            break
        
    model.load_state_dict(best_state)
    
    return model, best_epoch


def main():
    print("Device:", DEVICE)
    
    df = pd.read_parquet(DATA_PATH)
    
    if "target_date" not in df.columns:
        raise ValueError(
            "target_date missing. Re-run the updated "
            "merge_market_data.py first."
        )
        
    results = []
    
    for ticker in TICKERS:
        stock, sigma = prepare_stock(df, ticker)
        
        print(f"\n===== {ticker} =====")
        print(f"Training sigma: {sigma:.4f}%")

        for name, features in EXPERIMENTS.items():
            # Sequences and train-only scaling are shared across random seeds.
            data = make_sequences(stock, features)

            for seed in SEEDS:
                model, best_epoch = train_transformer(
                    data, len(features), seed
                )

                X_val, y_val = data["val"]
                val_loader = make_loader(X_val, y_val)

                y_true, y_pred = predict(
                    model, val_loader
                )
                metrics = evaluate(y_true, y_pred)

                cm = confusion_matrix(
                    y_true, y_pred, labels=[0, 1, 2]
                )

                print(
                    f"\n{name} | Seed {seed} | "
                    f"Epoch {best_epoch}"
                )
                print(
                    "Actual:",
                    np.bincount(y_true, minlength=3)
                )
                print(
                    "Predicted:",
                    np.bincount(y_pred, minlength=3)
                )
                print("Confusion matrix:")
                print(cm)
                print(
                    f"Validation macro-F1: "
                    f"{metrics['macro_f1']:.4f}"
                )

                results.append({
                    "ticker": ticker,
                    "model": name,
                    "seed": seed,
                    "sigma": sigma,
                    "best_epoch": best_epoch,
                    "validation_samples": len(y_true),
                    **metrics,
                })

    RESULTS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\n===== MEAN VALIDATION RESULTS =====")

    summary = (
        results_df
        .groupby(["ticker", "model"])
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=(
                "balanced_accuracy", "mean"
            ),
            movement_recall_mean=(
                "avg_movement_recall", "mean"
            ),
        )
        .round(4)
    )

    print(summary.to_string())
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()