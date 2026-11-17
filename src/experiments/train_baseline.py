import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.early_fusion_lstm import EarlyFusionLSTM


DATA_PATH = Path("src/data/stock_news_merged.parquet")
RESULTS_PATH = Path("results/model_a_returns_sqrt_weighted.csv")

TICKERS = ["AAPL", "AMZN", "TSLA"]

PRICE_FEATURES = [
    "daily_return",
    "intraday_return",
    "high_low_range",
    "overnight_return",
    "volatility_5d",
    "relative_volume",
]

NEWS_META = ["news_count", "has_news"]

SENTIMENT_FEATURES = [
    "sentiment_negative",
    "sentiment_neutral",
    "sentiment_positive",
]

EMOTION_FEATURES = [
    "emotion_anger",
    "emotion_disgust",
    "emotion_fear",
    "emotion_joy",
    "emotion_sadness",
    "emotion_surprise",
    "emotion_neutral",
]

EXPERIMENTS = {
    "M0_price": PRICE_FEATURES,
    "M0b_volume": PRICE_FEATURES + NEWS_META,
    "M1_sentiment": PRICE_FEATURES + NEWS_META + SENTIMENT_FEATURES,
    "M2_emotion": PRICE_FEATURES + NEWS_META + EMOTION_FEATURES,
    "M3_combined": (
        PRICE_FEATURES + NEWS_META
        + SENTIMENT_FEATURES + EMOTION_FEATURES
    ),
}

SEQUENCE_LENGTH = 10
EPOCHS = 50
PATIENCE = 8
BATCH_SIZE = 32
LEARNING_RATE = 0.001
SEED = 42

TRAIN_END = pd.Timestamp("2021-12-31")
VAL_END = pd.Timestamp("2022-12-31")

CLASS_NAMES = ["decrease", "stable", "increase"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_stock(df, ticker):
    stock = (
        df[df["ticker"] == ticker]
        .sort_values("trading_date")
        .copy()
        .reset_index(drop=True)
    )

    stock["trading_date"] = pd.to_datetime(
        stock["trading_date"]
    )

    # Input from day t predicts the return realized at the next trading session
    stock["target_date"] = pd.to_datetime(
        stock["target_date"]
    )

    stock = stock.dropna(
        subset=["target_date", "next_day_return"]
    ).copy()

    # Calculate movement threshold from training targets only, separately for each stock
    train_returns = stock.loc[
        stock["target_date"] <= TRAIN_END,
        "next_day_return",
    ]

    if len(train_returns) == 0:
        raise ValueError(f"No training data for {ticker}")

    sigma = train_returns.std()

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Invalid threshold for {ticker}")

    # 0: significant decrease
    # 1: stable
    # 2: significant increase
    stock["label"] = np.select(
        [
            stock["next_day_return"] < -sigma,
            stock["next_day_return"] > sigma,
        ],
        [0, 2],
        default=1,
    ).astype(np.int64)

    return stock, sigma


def make_sequences(stock, features, train_start=None):
    """
    Create historical input sequences for the model.

    Parameters
    ----------
    stock : pd.DataFrame
        Stock data containing features, labels,
        trading_date, and target_date.

    features : list
        Feature columns used by the model.

    train_start : str or None
        First eligible training date.
        None uses the full available history.

    Returns
    -------
    dict
        Training, validation, and test sequences.
    """

    dates = pd.to_datetime(
        stock["trading_date"]
    )

    target_dates = pd.to_datetime(
        stock["target_date"]
    )

    values = stock[features].to_numpy(
        dtype=np.float32
    )

    labels = stock["label"].to_numpy(
        dtype=np.int64
    )

    train_mask = target_dates <= TRAIN_END

    if train_start is not None:
        train_start = pd.Timestamp(train_start)

        train_mask = (
            train_mask
            & (target_dates >= train_start)
        )

    if not train_mask.any():
        raise ValueError(
            "No training observations found "
            "for the selected train_start."
        )

    scaler = StandardScaler()

    scaler.fit(values[train_mask])

    values = scaler.transform(
        values
    ).astype(np.float32)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values found after scaling."
        )

    X = []
    y = []
    splits = []

    for end in range(
        SEQUENCE_LENGTH - 1,
        len(stock),
    ):
        start = end - SEQUENCE_LENGTH + 1

        target_date = target_dates.iloc[end]

        # Determine which chronological split contains the prediction target.
        if target_date <= TRAIN_END:
            split = "train"

        elif target_date <= VAL_END:
            split = "val"

        else:
            split = "test"

        # Exclude training examples before the requested training start.
        if (
            split == "train"
            and train_start is not None
            and target_date < train_start
        ):
            continue

        # Do not allow windows to cross outside the selected training-history period.
        if (
            split == "train"
            and train_start is not None
            and dates.iloc[start] < train_start
        ):
            continue

        X.append(
            values[start:end + 1]
        )

        y.append(
            labels[end]
        )

        splits.append(split)

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    y = np.asarray(
        y,
        dtype=np.int64,
    )

    splits = np.asarray(splits)

    result = {}

    for split in ["train", "val", "test"]:
        mask = splits == split

        if not mask.any():
            raise ValueError(
                f"No sequences found for '{split}'."
            )

        result[split] = (
            X[mask],
            y[mask],
        )

    return result


def make_loader(X, y, shuffle=False):
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )


@torch.no_grad()
def predict(model, loader):
    model.eval()

    predictions = []
    targets = []

    for X, y in loader:
        X = X.to(DEVICE)

        logits = model(X)
        pred = logits.argmax(dim=1).cpu().numpy()

        predictions.extend(pred.tolist())
        targets.extend(y.numpy().tolist())

    return np.asarray(targets), np.asarray(predictions)


def evaluate(y_true, y_pred):
    recalls = recall_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        ),
        "recall_decrease": recalls[0],
        "recall_stable": recalls[1],
        "recall_increase": recalls[2],
        "avg_movement_recall": (recalls[0] + recalls[2]) / 2,
    }


def train_model(data, input_size):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val)

    model = EarlyFusionLSTM(
        input_size=input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        num_classes=3,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Calculate class weights from training data only
    class_counts = np.bincount(y_train, minlength=3)
    
    if np.any(class_counts == 0):
        raise ValueError(
            f"Training split is missing classes: {class_counts}"
        )
        
    class_weights = np.sqrt(
        len(y_train) / (3.0 * class_counts)
    )
        
    # Inverse-frequency weighting
    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE,
    )
    
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )
    
    print("Training class counts:", class_counts)
    print("Class weights:", class_weights.cpu().numpy())

    best_score = -1.0
    best_state = None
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

        val_true, val_pred = predict(model, val_loader)
        val_score = f1_score(
            val_true,
            val_pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )

        if val_score > best_score + 1e-5:
            best_score = val_score
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, best_score, epoch + 1


def main():
    set_seed(SEED)

    print("Device:", DEVICE)

    df = pd.read_parquet(DATA_PATH)
    results = []

    for ticker in TICKERS:
        stock, sigma = prepare_stock(df, ticker)

        print(f"\n===== {ticker} =====")
        print(f"Training sigma: {sigma:.4f}%")

        for experiment, features in EXPERIMENTS.items():
            # Reset random seed so configurations share the same reproducibility setup
            set_seed(SEED)

            data = make_sequences(stock, features, train_start=None)

            print(f"\nTraining {experiment}...")

            model, val_f1, epochs_run = train_model(
                data, len(features)
            )

            X_test, y_test = data["test"]
            test_loader = make_loader(X_test, y_test)

            y_true, y_pred = predict(model, test_loader)
            metrics = evaluate(y_true, y_pred)
            
            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1, 2],
            )
            
            print("\nTrue class counts:",
                  np.bincount(y_true, minlength=3))
            
            print("Predicted class counts:",
                  np.bincount(y_pred, minlength=3))
            
            print("Confusion matrix:")
            print(cm)
            
            print("Movement precision:")
            
            for class_id, name in [(0, "Decrease"), (2, "Increase")]:
                predicted = cm[:, class_id].sum()
                correct = cm[class_id, class_id]
                
                precision = correct / predicted if predicted > 0 else 0.0
                
                print(f"    {name}: {precision:.4f}")

            results.append({
                "ticker": ticker,
                "model": experiment,
                "seed": SEED,
                "sigma": sigma,
                "features": len(features),
                "epochs": epochs_run,
                "validation_macro_f1": val_f1,
                "test_samples": len(y_test),
                "loss": "weighted_cross_entropy",
                **metrics,
            })

            print(
                f"Test macro-F1: {metrics['macro_f1']:.4f} | "
                f"Movement recall: "
                f"{metrics['avg_movement_recall']:.4f}"
            )

    RESULTS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\n===== FINAL RESULTS =====")
    print(
        results_df[
            [
                "ticker",
                "model",
                "macro_f1",
                "balanced_accuracy",
                "avg_movement_recall",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()