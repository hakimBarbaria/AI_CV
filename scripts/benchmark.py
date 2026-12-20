import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.metrics_dir).glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "f1_macro" not in data or "model" not in data:
            continue
        rows.append(
            {
                "model": data["model"],
                "type": data.get("type", "unknown"),
                "accuracy": round(data["accuracy"], 4),
                "f1_macro": round(data["f1_macro"], 4),
                "f1_weighted": round(data["f1_weighted"], 4),
                "invalid_predictions": data.get("num_invalid_predictions", 0),
            }
        )

    df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "benchmark.csv", index=False)

    header = list(df.columns)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in header) + " |")
    (out_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
