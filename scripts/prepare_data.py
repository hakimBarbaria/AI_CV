import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from fer_ce.data.class_stats import class_counts, imbalance_ratio, plot_distribution
from fer_ce.data.face_detection import FaceCropper
from fer_ce.training.utils import ensure_dir, load_yaml, save_json, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    paths = cfg["paths"]
    columns = cfg["columns"]
    image_size = cfg["image_size"]
    seed = cfg["split"]["seed"]
    set_seed(seed)

    raw_dir = Path(paths["raw_dir"])
    processed_dir = ensure_dir(paths["processed_dir"])
    splits_dir = ensure_dir(paths["splits_dir"])

    annotations = pd.read_csv(paths["annotations"])
    au_columns = [c for c in annotations.columns if c.startswith(columns["au_prefix"])]
    annotations[columns["label"]] = annotations[columns["label"]].astype(str)
    class_names = sorted(annotations[columns["label"]].unique().tolist())

    cropper = None
    if cfg["face_detection"]["enabled"]:
        cropper = FaceCropper(
            image_size=image_size,
            margin=cfg["face_detection"]["margin"],
            min_confidence=cfg["face_detection"]["min_confidence"],
        )

    records = []
    skipped = 0
    no_face = 0
    for idx, row in tqdm(annotations.iterrows(), total=len(annotations)):
        source = raw_dir / str(row[columns["image"]])
        try:
            image = Image.open(source).convert("RGB")
        except Exception:
            skipped += 1
            continue

        if cropper is not None:
            face, detected = cropper.crop(image)
        else:
            face, detected = image.resize((image_size, image_size), Image.BICUBIC), True
        if not detected:
            no_face += 1

        image_id = f"{idx:06d}"
        target = processed_dir / f"{image_id}.jpg"
        face.save(target, quality=95)

        record = {
            "image_id": image_id,
            "image_path": target.as_posix(),
            "label": row[columns["label"]],
            "face_detected": int(detected),
        }
        for column in au_columns:
            record[column] = row[column]
        records.append(record)

    df = pd.DataFrame(records)
    holdout = cfg["split"]["val_size"] + cfg["split"]["test_size"]
    train_df, holdout_df = train_test_split(
        df, test_size=holdout, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=cfg["split"]["test_size"] / holdout,
        stratify=holdout_df["label"],
        random_state=seed,
    )

    split_csvs = {}
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        path = splits_dir / f"{name}.csv"
        part.sort_values("image_id").to_csv(path, index=False)
        split_csvs[name] = path

    save_json(class_names, splits_dir / "classes.json")

    table = plot_distribution(split_csvs, class_names, "results/figures/class_distribution.png")
    train_counts = class_counts(
        [class_names.index(l) for l in train_df["label"]], len(class_names)
    )
    save_json(
        {
            "num_images": len(df),
            "skipped_unreadable": skipped,
            "face_not_detected": no_face,
            "num_classes": len(class_names),
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "seed": seed,
            "train_imbalance_ratio": imbalance_ratio(train_counts),
            "counts_per_split": table.to_dict(),
        },
        "results/stats/dataset_summary.json",
    )
    print(table)


if __name__ == "__main__":
    main()
