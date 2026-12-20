import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from fer_ce.data.class_stats import class_counts, imbalance_ratio, plot_distribution
from fer_ce.data.rafce_labels import CLASS_NAMES, load_rafce_annotations
from fer_ce.training.utils import ensure_dir, load_yaml, save_json, set_seed

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def build_image_index(images_dir):
    index = {}
    duplicates = 0
    for path in sorted(Path(images_dir).rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.name in index:
            duplicates += 1
            continue
        index[path.name] = path
    return index, duplicates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    paths = cfg["paths"]
    au_prefix = cfg["columns"]["au_prefix"]
    image_size = cfg["image_size"]
    set_seed(cfg["split"]["seed"])

    processed_dir = ensure_dir(paths["processed_dir"])
    splits_dir = ensure_dir(paths["splits_dir"])

    annotations = load_rafce_annotations(
        paths["emolabel"], paths["aulabel"], paths["partition"], au_prefix=au_prefix
    )
    au_columns = [c for c in annotations.columns if c.startswith(au_prefix)]

    index, duplicates = build_image_index(paths["images_dir"])
    if not index:
        raise FileNotFoundError(f"No images found in {paths['images_dir']}")
    if duplicates:
        print(f"warning: {duplicates} duplicate file names ignored in {paths['images_dir']}")

    cropper = None
    if cfg["face_detection"]["enabled"]:
        from fer_ce.data.face_detection import FaceCropper

        cropper = FaceCropper(
            image_size=image_size,
            margin=cfg["face_detection"]["margin"],
            min_confidence=cfg["face_detection"]["min_confidence"],
        )

    records = []
    missing = 0
    unreadable = 0
    no_face = 0
    for _, row in tqdm(annotations.iterrows(), total=len(annotations)):
        source = index.get(row["image"])
        if source is None:
            missing += 1
            continue
        try:
            image = Image.open(source).convert("RGB")
        except Exception:
            unreadable += 1
            continue

        if cropper is not None:
            face, detected = cropper.crop(image)
        else:
            face, detected = image.resize((image_size, image_size), Image.BICUBIC), True
        if not detected:
            no_face += 1

        target = processed_dir / f"{row['image_id']}.jpg"
        face.save(target, quality=95)

        record = {
            "image_id": row["image_id"],
            "image_path": target.as_posix(),
            "label": row["label"],
            "label_id": int(row["label_id"]),
            "split": row["split"],
            "face_detected": int(detected),
            "au_raw": row["au_raw"],
        }
        for column in au_columns:
            record[column] = int(row[column])
        records.append(record)

    if not records:
        raise RuntimeError("No image could be matched with the annotation files")

    df = pd.DataFrame(records)
    split_csvs = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].sort_values("image_id")
        path = splits_dir / f"{split}.csv"
        part.to_csv(path, index=False)
        split_csvs[split] = path

    save_json(CLASS_NAMES, splits_dir / "classes.json")

    table = plot_distribution(
        split_csvs, CLASS_NAMES, "results/figures/class_distribution.png"
    )
    train_counts = class_counts(
        df.loc[df["split"] == "train", "label_id"].tolist(), len(CLASS_NAMES)
    )
    save_json(
        {
            "num_images": len(df),
            "missing_images": missing,
            "unreadable_images": unreadable,
            "face_not_detected": no_face,
            "num_classes": len(CLASS_NAMES),
            "num_aus": len(au_columns),
            "train_size": int((df["split"] == "train").sum()),
            "val_size": int((df["split"] == "val").sum()),
            "test_size": int((df["split"] == "test").sum()),
            "train_imbalance_ratio": imbalance_ratio(train_counts),
            "counts_per_split": table.to_dict(),
        },
        "results/stats/dataset_summary.json",
    )
    print(table)
    if missing:
        print(f"warning: {missing} annotated images were not found in {paths['images_dir']}")


if __name__ == "__main__":
    main()
