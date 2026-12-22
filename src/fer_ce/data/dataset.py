from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from fer_ce.data.class_stats import make_weighted_sampler
from fer_ce.data.transforms import build_transforms


class FERCEDataset(Dataset):
    def __init__(self, csv_path, class_names, root=".", transform=None, au_prefix=None):
        self.df = pd.read_csv(csv_path, dtype={"image_id": str})
        self.df["label"] = self.df["label"].astype(str)
        self.root = Path(root)
        self.transform = transform
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.labels = [self.class_to_idx[label] for label in self.df["label"]]
        self.au_columns = (
            [c for c in self.df.columns if c.startswith(au_prefix)] if au_prefix else []
        )
        if self.au_columns:
            self.df[self.au_columns] = self.df[self.au_columns].fillna(0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(self.root / row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.au_columns:
            aus = torch.tensor(
                row[self.au_columns].to_numpy(dtype="float32"), dtype=torch.float32
            )
        else:
            aus = torch.zeros(0, dtype=torch.float32)
        return {
            "image": image,
            "label": self.labels[idx],
            "aus": aus,
            "image_id": str(row["image_id"]),
        }


def get_dataloaders(
    data_cfg,
    class_names,
    normalize="imagenet",
    batch_size=None,
    imbalance="none",
    num_workers=None,
):
    image_size = data_cfg["image_size"]
    splits_dir = Path(data_cfg["paths"]["splits_dir"])
    aug_cfg = data_cfg.get("augmentation")
    au_prefix = data_cfg["columns"].get("au_prefix")
    batch_size = batch_size or data_cfg["loader"]["batch_size"]
    workers = (
        data_cfg["loader"]["num_workers"] if num_workers is None else num_workers
    )

    datasets = {}
    for split in ("train", "val", "test"):
        datasets[split] = FERCEDataset(
            splits_dir / f"{split}.csv",
            class_names,
            transform=build_transforms(
                image_size, split == "train", aug_cfg, normalize
            ),
            au_prefix=au_prefix,
        )

    sampler = None
    if imbalance == "sampler":
        sampler = make_weighted_sampler(datasets["train"].labels, len(class_names))

    pin_memory = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=workers,
            pin_memory=pin_memory,
            drop_last=True,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin_memory,
        ),
    }
    return datasets, loaders
