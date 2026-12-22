import copy
from pathlib import Path

import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from fer_ce.data.class_stats import make_weighted_sampler
from fer_ce.data.dataset import FERCEDataset
from fer_ce.evaluation.classification import evaluate_predictions_csv, load_class_names
from fer_ce.models.vllm_wrapper import VisionLLM
from fer_ce.prompts.templates import build_prompt, build_target
from fer_ce.training.utils import (
    get_device,
    get_logger,
    load_yaml,
    save_json,
    set_seed,
)


def collate(batch):
    return {
        "image": [b["image"] for b in batch],
        "label": [b["label"] for b in batch],
        "aus": [b["aus"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
    }


def make_dataset(data_cfg, class_names, split, limit=None):
    splits_dir = Path(data_cfg["paths"]["splits_dir"])
    dataset = FERCEDataset(
        splits_dir / f"{split}.csv",
        class_names,
        transform=None,
        au_prefix=data_cfg["columns"].get("au_prefix"),
    )
    if limit:
        return dataset, Subset(dataset, range(min(limit, len(dataset))))
    return dataset, dataset


def active_au_numbers(dataset, aus):
    prefix_len = len(dataset.au_columns[0].rstrip("0123456789")) if dataset.au_columns else 0
    numbers = [int(c[prefix_len:]) for c in dataset.au_columns]
    return [n for n, v in zip(numbers, aus.tolist()) if v > 0]


def make_loader(subset, batch_size, shuffle=False, sampler=None):
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=collate,
        num_workers=0,
    )


@torch.no_grad()
def generate_predictions(llm, loader, prompt, class_names, clip=None, desc="predict"):
    rows = []
    for batch in tqdm(loader, desc=desc, leave=False):
        if clip is not None:
            preds = [
                {"label": label, "explanation": "", "raw": label}
                for label in clip.predict(batch["image"])
            ]
        else:
            preds = llm.predict(batch["image"], prompt, class_names)
        for image_id, true_idx, pred in zip(batch["image_id"], batch["label"], preds):
            rows.append(
                {
                    "image_id": image_id,
                    "true_label": class_names[true_idx],
                    "pred_label": pred["label"],
                    "explanation": pred["explanation"],
                    "raw_output": pred["raw"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_and_save(df, class_names, run_name, extra, logger):
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    csv_path = Path("results/predictions") / f"{run_name}.csv"
    df.to_csv(csv_path, index=False)
    metrics = evaluate_predictions_csv(
        csv_path, class_names, model_name=run_name, model_type="vision_llm"
    )
    metrics.update(extra)
    save_json(metrics, f"results/metrics/{run_name}.json")
    logger.info(
        "%s test_acc=%.4f test_f1_macro=%.4f invalid=%d",
        run_name, metrics["accuracy"], metrics["f1_macro"], metrics["num_invalid_predictions"],
    )
    return metrics


def train_lora(llm, cfg, data_cfg, class_names, prompt, logger, name):
    from fer_ce.models.lora import apply_lora, save_adapter

    train_cfg = cfg["train"]
    llm = apply_lora(llm, cfg["lora"], train_cfg.get("gradient_checkpointing", False))
    params = [p for p in llm.model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in llm.model.parameters())
    trainable = sum(p.numel() for p in params)
    logger.info("params=%d trainable=%d (%.3f%%)", total, trainable, 100 * trainable / total)

    train_ds, train_set = make_dataset(data_cfg, class_names, "train", train_cfg.get("max_train_samples"))
    val_ds, val_set = make_dataset(data_cfg, class_names, "val", train_cfg.get("max_val_samples"))
    sampler = None
    if train_cfg.get("imbalance") == "sampler":
        labels = [train_ds.labels[i] for i in range(len(train_set))]
        sampler = make_weighted_sampler(labels, len(class_names))
    train_loader = make_loader(train_set, train_cfg["batch_size"], shuffle=True, sampler=sampler)
    val_loader = make_loader(val_set, train_cfg["batch_size"])

    with_expl = train_cfg.get("with_explanation", True)

    def to_batch(batch, dataset):
        answers = [
            build_target(
                class_names[label],
                active_au_numbers(dataset, aus),
                with_explanation=with_expl,
            )
            for label, aus in zip(batch["label"], batch["aus"])
        ]
        return llm.training_batch(batch["image"], prompt, answers)

    optimizer = AdamW(params, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    accum = train_cfg.get("grad_accum_steps", 1)
    steps_total = max(1, train_cfg["epochs"] * len(train_loader) // accum)
    warmup = int(train_cfg.get("warmup_ratio", 0.05) * steps_total)

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / max(warmup, 1)
        return max(0.0, (steps_total - s) / max(steps_total - warmup, 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_fp16 = llm.device.type == "cuda" and next(llm.model.parameters()).dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    amp_dtype = None
    if llm.device.type == "cuda":
        amp_dtype = torch.bfloat16 if cfg["model"].get("dtype") == "bfloat16" else torch.float16

    adapter_dir = Path("checkpoints") / name / "adapter"
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, train_cfg["epochs"] + 1):
        llm.model.train()
        running, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}", leave=False), 1):
            inputs = to_batch(batch, train_ds)
            with torch.autocast(device_type=llm.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = llm.model(**inputs).loss
            scaler.scale(loss / accum).backward()
            running += loss.item() * len(batch["label"])
            seen += len(batch["label"])
            if i % accum == 0 or i == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, train_cfg.get("max_grad_norm", 1.0))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        train_loss = running / max(seen, 1)

        llm.model.eval()
        val_running, val_seen = 0.0, 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="val", leave=False):
                inputs = to_batch(batch, val_ds)
                with torch.autocast(device_type=llm.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = llm.model(**inputs).loss
                val_running += loss.item() * len(batch["label"])
                val_seen += len(batch["label"])
        val_loss = val_running / max(val_seen, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "lr": optimizer.param_groups[0]["lr"]})
        logger.info("epoch=%d train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)

        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            save_adapter(llm, adapter_dir)
        else:
            stale += 1
            if stale >= train_cfg.get("patience", 2):
                logger.info("early stopping at epoch %d", epoch)
                break

    save_json(history, f"results/history/{name}.json")
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "total_parameters": total,
        "trainable_parameters": trainable,
    }, adapter_dir


def run(config_path):
    cfg = load_yaml(config_path)
    data_cfg = load_yaml(cfg["data_config"])
    eval_cfg = cfg.get("eval", {})
    name = cfg["name"]
    model_cfg = cfg["model"]

    set_seed(cfg.get("seed", 42))
    logger = get_logger(name, f"results/history/{name}.log")
    class_names = load_class_names(Path(data_cfg["paths"]["splits_dir"]) / "classes.json")
    logger.info("task=%s model=%s device=%s", cfg["task"], model_cfg.get("name"), get_device())

    _, test_set = make_dataset(data_cfg, class_names, "test", eval_cfg.get("max_test_samples"))
    test_loader = make_loader(test_set, eval_cfg.get("batch_size", 8))

    if model_cfg["kind"] == "clip_zeroshot":
        from fer_ce.models.clip_zeroshot import CLIPZeroShot

        clip = CLIPZeroShot(model_cfg["name"], class_names, model_cfg.get("template", "a photo of a person with a {} facial expression"))
        df = generate_predictions(None, test_loader, None, class_names, clip=clip)
        return evaluate_and_save(df, class_names, name, {"prompt": "clip_template"}, logger)

    llm = VisionLLM(
        model_cfg["name"],
        kind=model_cfg["kind"],
        load_in_4bit=model_cfg.get("load_in_4bit", False),
        dtype=model_cfg.get("dtype", "float16"),
        max_new_tokens=eval_cfg.get("max_new_tokens", 96),
        processor_kwargs=model_cfg.get("processor_kwargs"),
    )

    extra = {"base_model": model_cfg["name"], "mode": "zero_shot"}
    if cfg["task"] == "vllm_lora":
        prompt_name = cfg["prompt"]
        prompt = build_prompt(prompt_name, class_names)
        train_info, adapter_dir = train_lora(llm, cfg, data_cfg, class_names, prompt, logger, name)
        extra.update(train_info)
        extra["mode"] = "lora"
        prompts = [prompt_name]
        from fer_ce.models.lora import restore_adapter

        restore_adapter(llm, adapter_dir)  # evaluate the best epoch, not the last
    else:
        prompts = cfg["prompts"]
        if model_cfg.get("adapter_path"):
            from fer_ce.models.lora import load_adapter

            llm = load_adapter(llm, model_cfg["adapter_path"])
            extra["mode"] = "lora"

    results = {}
    for prompt_name in prompts:
        prompt = build_prompt(prompt_name, class_names)
        df = generate_predictions(llm, test_loader, prompt, class_names, desc=prompt_name)
        run_name = name if len(prompts) == 1 else f"{name}_{prompt_name}"
        results[run_name] = evaluate_and_save(
            df, class_names, run_name, {**extra, "prompt": prompt_name}, logger
        )
    return results
