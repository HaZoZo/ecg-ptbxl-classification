"""Evaluation helpers shared by every model, so all results are comparable.

Multi-label task: each ECG can have several of the 5 superclasses, so a
model outputs 5 independent probabilities (sigmoid), not a softmax.

Main metric: macro ROC-AUC (as in the PTB-XL benchmark).
Also reported: F1, precision, recall per class, with decision thresholds
tuned on the VALIDATION set (never on the test set).
"""
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, multilabel_confusion_matrix,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

from .config import CLASS_COLORS, CLASS_NAMES, RESULTS_DIR, SUPERCLASSES


def tune_thresholds(y_val, p_val, grid=np.linspace(0.05, 0.95, 91)):
    """Per class, pick the probability threshold that maximises F1 on validation."""
    th = np.zeros(y_val.shape[1])
    for j in range(y_val.shape[1]):
        scores = [f1_score(y_val[:, j], p_val[:, j] >= t, zero_division=0) for t in grid]
        th[j] = grid[int(np.argmax(scores))]
    return th


def evaluate_multilabel(y_true, y_prob, thresholds=0.5, classes=SUPERCLASSES):
    """All metrics for one model on one split. Returns a dict (JSON-friendly)."""
    th = np.broadcast_to(np.asarray(thresholds, dtype=float), (len(classes),))
    y_pred = (y_prob >= th).astype(int)
    per_class = {}
    for j, c in enumerate(classes):
        per_class[c] = {
            "auc": float(roc_auc_score(y_true[:, j], y_prob[:, j])),
            "f1": float(f1_score(y_true[:, j], y_pred[:, j], zero_division=0)),
            "precision": float(precision_score(y_true[:, j], y_pred[:, j], zero_division=0)),
            "recall": float(recall_score(y_true[:, j], y_pred[:, j], zero_division=0)),
            "threshold": float(th[j]),
            "support": int(y_true[:, j].sum()),
        }
    return {
        "macro_auc": float(np.mean([v["auc"] for v in per_class.values()])),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "exact_match": float((y_pred == y_true).all(axis=1).mean()),
        "per_class": per_class,
    }


def save_results(model_name, test_metrics, val_metrics=None, extra=None,
                 results_dir=RESULTS_DIR):
    """Write reports/results/<model_name>.json and update comparison.csv.

    comparison.csv is THE table of all models in the report: every team
    member calls this function at the end of their notebook.
    """
    os.makedirs(results_dir, exist_ok=True)
    record = {"model": model_name, "date": datetime.now().isoformat(timespec="seconds"),
              "test": test_metrics, "val": val_metrics, "extra": extra or {}}
    with open(os.path.join(results_dir, f"{model_name}.json"), "w") as f:
        json.dump(record, f, indent=2)

    row = {"model": model_name,
           "test_macro_auc": round(test_metrics["macro_auc"], 4),
           "test_macro_f1": round(test_metrics["macro_f1"], 4),
           **{f"auc_{c}": round(v["auc"], 4) for c, v in test_metrics["per_class"].items()}}
    if val_metrics:
        row["val_macro_auc"] = round(val_metrics["macro_auc"], 4)
    for k, v in (extra or {}).items():
        if isinstance(v, (int, float, str)):
            row[k] = v
    path = os.path.join(results_dir, "comparison.csv")
    table = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(table):
        table = table[table["model"] != model_name]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.sort_values("test_macro_auc", ascending=False).to_csv(path, index=False)
    return table


def metrics_table(metrics):
    """Per-class metrics as a DataFrame (for display in notebooks)."""
    df = pd.DataFrame(metrics["per_class"]).T
    df.index = [f"{c} ({CLASS_NAMES[c]})" for c in df.index]
    return df[["auc", "f1", "precision", "recall", "threshold", "support"]]


def plot_roc_curves(y_true, y_prob, title="ROC curves (test set)", ax=None,
                    classes=SUPERCLASSES):
    ax = ax or plt.subplots(figsize=(5.5, 5))[1]
    for j, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true[:, j], y_prob[:, j])
        auc = roc_auc_score(y_true[:, j], y_prob[:, j])
        ax.plot(fpr, tpr, lw=1.8, color=CLASS_COLORS.get(c), label=f"{c}  AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", fontsize=9)
    return ax


def plot_confusion_per_class(y_true, y_prob, thresholds=0.5, classes=SUPERCLASSES,
                             title="Confusion matrix per class (test set)"):
    """One 2x2 matrix per superclass (the multi-label version of a confusion matrix)."""
    th = np.broadcast_to(np.asarray(thresholds, dtype=float), (len(classes),))
    cms = multilabel_confusion_matrix(y_true, (y_prob >= th).astype(int))
    fig, axes = plt.subplots(1, len(classes), figsize=(3.0 * len(classes), 3.0))
    for ax, c, cm in zip(axes, classes, cms):
        ax.imshow(cm, cmap="Blues")
        for (i, k), v in np.ndenumerate(cm):
            ax.text(k, i, f"{v}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "#0b0b0b", fontsize=11)
        ax.set_xticks([0, 1], ["no", "yes"])
        ax.set_yticks([0, 1], ["no", "yes"])
        ax.set_xlabel("predicted")
        ax.set_title(c, fontsize=11)
        ax.grid(False)
    axes[0].set_ylabel("true")
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig
