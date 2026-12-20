import argparse
from pathlib import Path

from fer_ce.evaluation.classification import evaluate_predictions_csv, load_class_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--classes", default="data/splits/classes.json")
    parser.add_argument("--name", default=None)
    parser.add_argument("--type", default="unknown", choices=["vision_only", "vision_llm", "unknown"])
    args = parser.parse_args()

    class_names = load_class_names(args.classes)
    metrics = evaluate_predictions_csv(
        args.predictions,
        class_names,
        model_name=args.name or Path(args.predictions).stem,
        model_type=args.type,
    )
    print(f"accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
