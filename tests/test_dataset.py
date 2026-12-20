import numpy as np
import pandas as pd
import torch
from PIL import Image

from fer_ce.data.class_stats import class_counts, class_weights
from fer_ce.data.dataset import FERCEDataset
from fer_ce.data.transforms import build_transforms

CLASSES = ["a", "b", "c"]


def make_csv(tmp_path, n=6):
    rows = []
    for i in range(n):
        path = tmp_path / f"img_{i}.jpg"
        array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(array).save(path)
        rows.append(
            {
                "image_id": f"{i:06d}",
                "image_path": str(path),
                "label": CLASSES[i % 3],
                "AU1": 1.0,
                "AU2": 0.0,
            }
        )
    csv_path = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_dataset_item(tmp_path):
    csv_path = make_csv(tmp_path)
    transform = build_transforms(32, train=False)
    dataset = FERCEDataset(csv_path, CLASSES, transform=transform, au_prefix="AU")
    assert len(dataset) == 6
    item = dataset[1]
    assert item["image"].shape == (3, 32, 32)
    assert item["label"] == 1
    assert item["aus"].shape == (2,)
    assert item["image_id"] == "000001"


def test_dataset_without_aus(tmp_path):
    csv_path = make_csv(tmp_path)
    dataset = FERCEDataset(csv_path, CLASSES, transform=build_transforms(32, False))
    assert dataset[0]["aus"].numel() == 0


def test_train_transform_shape():
    transform = build_transforms(
        32,
        train=True,
        aug_cfg={"horizontal_flip": 0.5, "rotation": 10, "brightness": 0.2, "erasing_prob": 1.0},
    )
    image = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
    assert transform(image).shape == (3, 32, 32)


def test_class_weights_favor_rare_classes():
    counts = class_counts([0, 0, 0, 0, 1, 1, 2], 3)
    weights = class_weights(counts)
    assert counts.tolist() == [4, 2, 1]
    assert weights[2] > weights[1] > weights[0]
    assert torch.isclose(weights.sum(), torch.tensor(3.0))
