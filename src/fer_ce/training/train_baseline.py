import copy
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from fer_ce.data.class_stats import class_counts, class_weights
from fer_ce.data.dataset import get_dataloaders
from fer_ce.evaluation.classification import (
    compute_metrics,
    load_class_names,
    save_confusion_matrix,
)
from fer_ce.models.baselines import build_baseline, count_parameters
from fer_ce.models.clip_probe import CLIPLinearProbe
from fer_ce.training.utils import (
    get_device,
    get_logger,
    load_yaml,
    save_checkpoint,
    save_json,
    set_seed,
)


def build_model(cfg, num_classes):
    model_cfg = cfg["model"]
    if model_cfg["kind"] == "timm":
        return build_baseline(
            model_cfg["timm_name"],
            num_classes,
            model_cfg.get("pretrained", True),
            model_cfg.get("dropout", 0.0),
        )
    if model_cfg["kind"] == "clip_probe":
        return CLIPLinearProbe(
            model_cfg["clip_name"],
            num_classes,
            model_cfg.get("freeze_backbone", True),
            model_cfg.get("dropout", 0.0),
        )
    raise ValueError(model_cfg["kind"])


def build_scheduler(optimizer, epochs, warmup_epochs):
    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)
        return SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    return CosineAnnealingLR(optimizer, T_max=max(epochs, 1))


def run_epoch(model, loader, criterion, optimizer, scaler, device, amp, max_norm, train):
    model.train(train)
    use_amp = amp and device.type == "cuda"
    total_loss = 0.0
    seen = 0
    y_true, y_pred, image_ids = [], [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in tqdm(loader, leave=False):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * images.size(0)
            seen += images.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            image_ids.extend(batch["image_id"])
    return total_loss / max(seen, 1), y_true, y_pred, image_ids


def run(config_path):
    cfg = load_yaml(config_path)
    data_cfg = load_yaml(cfg["data_config"])
    train_cfg = cfg["train"]
    name = cfg["name"]

    set_seed(train_cfg["seed"])
    device = get_device()
    logger = get_logger(name, f"results/history/{name}.log")

    class_names = load_class_names(Path(data_cfg["paths"]["splits_dir"]) / "classes.json")
    datasets, loaders = get_dataloaders(
        data_cfg,
        class_names,
        normalize=cfg["normalize"],
        batch_size=train_cfg["batch_size"],
        imbalance=train_cfg["imbalance"],
    )

    model = build_model(cfg, len(class_names)).to(device)
    total_params, trainable_params = count_parameters(model)
    logger.info("device=%s params=%d trainable=%d", device, total_params, trainable_params)

    weight = None
    if train_cfg["imbalance"] == "class_weights":
        counts = class_counts(datasets["train"].labels, len(class_names))
        weight = class_weights(counts).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weight, label_smoothing=train_cfg.get("label_smoothing", 0.0)
    )
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = build_scheduler(
        optimizer, train_cfg["epochs"], train_cfg.get("warmup_epochs", 0)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["amp"] and device.type == "cuda")

    checkpoint_path = Path("checkpoints") / name / "best.pt"
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        train_loss, _, _, _ = run_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device,
            train_cfg["amp"], train_cfg["max_grad_norm"], True,
        )
        val_loss, val_true, val_pred, _ = run_epoch(
            model, loaders["val"], criterion, optimizer, scaler, device,
            train_cfg["amp"], train_cfg["max_grad_norm"], False,
        )
        scheduler.step()

        val_metrics = compute_metrics(
            [class_names[i] for i in val_true],
            [class_names[i] for i in val_pred],
            class_names,
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        logger.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_acc=%.4f val_f1=%.4f",
            epoch, train_loss, val_loss, val_metrics["accuracy"], val_metrics["f1_macro"],
        )

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            stale = 0
            save_checkpoint(
                checkpoint_path, model, optimizer, epoch, best_f1, class_names,
                copy.deepcopy(cfg),
            )
        else:
            stale += 1
            if stale >= train_cfg["patience"]:
                logger.info("early stopping at epoch %d", epoch)
                break

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model"])

    _, test_true, test_pred, test_ids = run_epoch(
        model, loaders["test"], criterion, optimizer, scaler, device,
        train_cfg["amp"], train_cfg["max_grad_norm"], False,
    )
    true_names = [class_names[i] for i in test_true]
    pred_names = [class_names[i] for i in test_pred]

    metrics = compute_metrics(true_names, pred_names, class_names)
    metrics.update(
        {
            "model": name,
            "type": cfg.get("type", "vision_only"),
            "best_epoch": best_epoch,
            "best_val_f1_macro": best_f1,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        }
    )
    logger.info("test_acc=%.4f test_f1_macro=%.4f", metrics["accuracy"], metrics["f1_macro"])

    save_json(metrics, f"results/metrics/{name}.json")
    save_json(history, f"results/history/{name}.json")
    save_confusion_matrix(true_names, pred_names, class_names, f"results/figures/{name}_confusion.png")

    predictions = pd.DataFrame(
        {
            "image_id": test_ids,
            "true_label": true_names,
            "pred_label": pred_names,
            "explanation": "",
        }
    )
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    predictions.to_csv(f"results/predictions/{name}.csv", index=False)
    return metrics
