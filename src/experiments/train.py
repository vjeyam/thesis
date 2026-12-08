"""Train the Transformer and share training helpers across models."""

import copy
import random

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.data.sequences import make_loader
from src.models.attention import AttentionTransformer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 456]
EPOCHS = 50
PATIENCE = 8
LEARNING_RATE = 0.0003


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def train_transformer(
    data, input_size, seed, model_factory=None, *, on_epoch_end=None
):
    set_seed(seed)

    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val)

    if model_factory is None:
        model_factory = AttentionTransformer
    model = model_factory(
        input_size=input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.2,
    ).to(DEVICE)

    counts = np.bincount(y_train, minlength=3)
    if np.any(counts == 0):
        raise ValueError(f"Missing training class: {counts}")

    weights = np.sqrt(len(y_train) / (3.0 * counts))
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        y_true, y_pred = predict(model, val_loader)
        val_f1 = f1_score(
            y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
        )

        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1

        if on_epoch_end is not None:
            on_epoch_end(model, epoch + 1, float(val_f1))

        if patience_counter >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, best_epoch