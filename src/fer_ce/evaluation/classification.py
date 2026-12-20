from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from fer_ce.training.utils import ensure_dir, load_json, save_json


def load_class_names(path="data/splits/classes.json"):
    return load_json(path)


def compute_metrics(y_true, y_pred, class_names):
    y_true = [str(y) for y in y_true]
    y_pred = [str(y) for y in y_pred]
    labels = list(class_names)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    invalid = sum(1 for p in y_pred if p not in set(labels))
    return {
        "num_samples": len(y_true),
        "num_invalid_predictions": invalid,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred, labels=labels, average="weighted", zero_division=0
            )
        ),
        "precision_macro": float(
            precision_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        ),
        "per_class": {c: report[c] for c in labels},
    }


def save_confusion_matrix(y_true, y_pred, class_names, out_path, normalize=True):
    labels = list(class_names)
    cm = confusion_matrix(
        [str(y) for y in y_true], [str(y) for y in y_pred], labels=labels
    ).astype(float)
    if normalize:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    size = max(8, int(len(labels) * 0.7))
    plt.figure(figsize=(size, size * 0.85))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else ".0f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
    )
    plt.xlabel("Prediction")
    plt.ylabel("Verite terrain")
    plt.xticks(rotation=60, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    ensure_dir(Path(out_path).parent)
    plt.savefig(out_path, dpi=200)
    plt.close()


def evaluate_predictions_csv(
    csv_path,
    class_names,
    model_name=None,
    model_type="unknown",
    metrics_dir="results/metrics",
    figures_dir="results/figures",
):
    df = pd.read_csv(csv_path)
    df["pred_label"] = df["pred_label"].fillna("unknown").astype(str)
    df["true_label"] = df["true_label"].astype(str)
    name = model_name or Path(csv_path).stem
    metrics = compute_metrics(df["true_label"], df["pred_label"], class_names)
    metrics["model"] = name
    metrics["type"] = model_type
    save_json(metrics, Path(metrics_dir) / f"{name}.json")
    save_confusion_matrix(
        df["true_label"],
        df["pred_label"],
        class_names,
        Path(figures_dir) / f"{name}_confusion.png",
    )
    return metrics
