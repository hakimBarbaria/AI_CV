from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def class_counts(labels, num_classes):
    return np.bincount(np.asarray(labels, dtype=int), minlength=num_classes)


def class_weights(counts, mode="inverse"):
    import torch

    counts = np.maximum(np.asarray(counts, dtype=float), 1.0)
    if mode == "sqrt_inverse":
        weights = 1.0 / np.sqrt(counts)
    else:
        weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels, num_classes):
    import torch
    from torch.utils.data import WeightedRandomSampler

    labels = np.asarray(labels, dtype=int)
    counts = np.maximum(class_counts(labels, num_classes), 1)
    sample_weights = 1.0 / counts[labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


def imbalance_ratio(counts):
    counts = np.asarray(counts, dtype=float)
    return float(counts.max() / max(counts.min(), 1.0))


def distribution_table(split_csvs, class_names):
    rows = {}
    for split, path in split_csvs.items():
        df = pd.read_csv(path)
        series = df["label"].astype(str).value_counts()
        rows[split] = [int(series.get(c, 0)) for c in class_names]
    return pd.DataFrame(rows, index=class_names)


def plot_distribution(split_csvs, class_names, out_path):
    table = distribution_table(split_csvs, class_names)
    ax = table.plot(kind="bar", figsize=(12, 5), width=0.85)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Distribution des classes par split")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    return table
