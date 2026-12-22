import argparse
import importlib

from fer_ce.training.utils import load_yaml

TASKS = {
    "baseline": "fer_ce.training.train_baseline",
    "vllm_lora": "fer_ce.training.train_vllm_lora",
    "vllm_zeroshot": "fer_ce.training.train_vllm_lora",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    module = importlib.import_module(TASKS[cfg["task"]])
    module.run(args.config)


if __name__ == "__main__":
    main()
