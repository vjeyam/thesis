"""Classification metrics shared by the thesis experiments."""

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)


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
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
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