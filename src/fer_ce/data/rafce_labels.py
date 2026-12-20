import re
from pathlib import Path

import pandas as pd

CLASS_NAMES = [
    "Happily surprised",
    "Happily disgusted",
    "Sadly fearful",
    "Sadly angry",
    "Sadly surprised",
    "Sadly disgusted",
    "Fearfully angry",
    "Fearfully surprised",
    "Fearfully disgusted",
    "Angrily surprised",
    "Angrily disgusted",
    "Disgustedly surprised",
    "Happily fearful",
    "Happily sad",
]

SPLIT_NAMES = {0: "train", 1: "test", 2: "val"}

AU_TOKEN = re.compile(r"([A-Z]*)(\d+)([A-Z]*)")


def read_pairs(path):
    pairs = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if not parts:
                continue
            pairs[parts[0]] = parts[1].strip() if len(parts) > 1 else ""
    return pairs


def parse_au_string(value):
    value = value.strip()
    if value == "" or value.lower() == "null":
        return set()
    numbers = set()
    for token in value.split("+"):
        match = AU_TOKEN.fullmatch(token.strip().upper())
        if match is None:
            raise ValueError(f"Unrecognised AU token: {token!r}")
        numbers.add(int(match.group(2)))
    return numbers


def load_rafce_annotations(
    emolabel_path, aulabel_path, partition_path, au_prefix="AU", class_names=None
):
    class_names = list(class_names or CLASS_NAMES)
    emotions = read_pairs(emolabel_path)
    aus = read_pairs(aulabel_path)
    partition = read_pairs(partition_path)

    if set(emotions) != set(partition):
        raise ValueError("emolabel and partition files do not list the same images")

    names = sorted(emotions)
    parsed = {name: parse_au_string(aus.get(name, "null")) for name in names}
    au_numbers = sorted(set().union(*parsed.values()))

    rows = []
    for name in names:
        label_id = int(emotions[name])
        row = {
            "image": name,
            "image_id": Path(name).stem,
            "label": class_names[label_id],
            "label_id": label_id,
            "split": SPLIT_NAMES[int(partition[name])],
            "au_raw": aus.get(name, "null"),
        }
        for number in au_numbers:
            row[f"{au_prefix}{number}"] = int(number in parsed[name])
        rows.append(row)
    return pd.DataFrame(rows)
