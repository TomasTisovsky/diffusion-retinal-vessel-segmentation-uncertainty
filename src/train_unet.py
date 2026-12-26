import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .dataset import load_fives_datasets
from .unet import UNet


ROOT = Path(__file__).resolve().parents[1]


def segmentation_loss(logits: Tensor, masks: Tensor) -> Tensor:
    probabilities = logits.float().sigmoid().flatten(1)
    targets = masks.flatten(1)
    overlap = (probabilities * targets).sum(dim=1)
    dice = (2 * overlap + 1) / (probabilities.sum(1) + targets.sum(1) + 1)
    return F.binary_cross_entropy_with_logits(logits, masks) + 1 - dice.mean()


@torch.inference_mode()
def evaluate(model: nn.Module, batches: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    sums = torch.zeros(2, device=device)
    count = 0
    for images, masks in batches:
        masks = masks.to(device).bool()
        predictions = model(images.to(device)) > 0
        true_positive = (predictions & masks).flatten(1).sum(1)
        positives = masks.flatten(1).sum(1)
        total = positives + predictions.flatten(1).sum(1)
        dice = torch.where(total > 0, 2 * true_positive / total.clamp_min(1), 1)
        sensitivity = torch.where(
            positives > 0, true_positive / positives.clamp_min(1), 1
        )
        sums += torch.stack((dice.sum(), sensitivity.sum()))
        count += images.shape[0]
    dice, sensitivity = (sums / count).tolist()
    return dice, sensitivity


def fit(
    model: nn.Module,
    run: str,
    config: dict,
    *,
    size: int = 512,
    crop: int | None = None,
    kind: str = "input",
    epochs: int = 80,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    validate_every: int = 1,
    smoke: bool = False,
    resume: bool = False,
) -> float:
    """Train a one-channel segmentation model and keep the best validation Dice.

    Writes checkpoints/<run>.pt (best), <run>_last.pt (for --resume) and
    outputs/training/<run>.csv.
    """
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if smoke:
        run += "_smoke"
    best_path = ROOT / "checkpoints" / f"{run}.pt"
    last_path = ROOT / "checkpoints" / f"{run}_last.pt"
    log_path = ROOT / "outputs" / "training" / f"{run}.csv"
    if best_path.exists() and not (resume or smoke):
        raise FileExistsError(f"{best_path} exists. Use --resume or another --run name.")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = load_fives_datasets(size=(size, size), kind=kind)
    training, validation = datasets["train"], datasets["val"]
    if smoke:
        training.pairs = training.pairs[:4]
        validation.pairs = training.pairs
    training.preload()
    validation.preload()
    if not smoke:
        training.for_training(crop)
    train_batches = DataLoader(training, batch_size=batch_size, shuffle=True,
                               drop_last=not smoke, pin_memory=True)
    eval_batches = DataLoader(validation, batch_size=1, pin_memory=True)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, learning_rate / 100)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    start, best_dice = 1, -1.0
    if resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        start, best_dice = state["epoch"] + 1, state["best_dice"]
    else:
        with log_path.open("w", newline="") as file:
            csv.writer(file).writerow(["epoch", "loss", "val_dice", "val_sensitivity", "seconds"])
    print(f"{run}: {device}, train {len(training)}, val {len(validation)}, "
          f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)

    for epoch in range(start, epochs + 1):
        began = time.time()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for images, masks in train_batches:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = segmentation_loss(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()
        schedule.step()
        mean_loss = loss_sum.item() / len(train_batches)
        if not np.isfinite(mean_loss):
            raise RuntimeError(f"Loss is not finite in epoch {epoch}.")

        if epoch % validate_every == 0 or epoch == epochs:
            dice, sensitivity = evaluate(model, eval_batches, device)
            with log_path.open("a", newline="") as file:
                csv.writer(file).writerow([epoch, f"{mean_loss:.5f}", f"{dice:.5f}",
                                           f"{sensitivity:.5f}", f"{time.time() - began:.1f}"])
            print(f"Epoch {epoch:03d} | loss {mean_loss:.4f} | Dice {dice:.4f} "
                  f"| sensitivity {sensitivity:.4f} | {time.time() - began:.0f} s", flush=True)
            if dice > best_dice:
                best_dice = dice
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "dice": dice,
                            "config": {**config, "size": size, "crop": crop, "kind": kind,
                                       "epochs": epochs, "batch_size": batch_size,
                                       "learning_rate": learning_rate}}, best_path)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_dice": best_dice}, last_path)

    if device.type == "cuda":
        peak_mib = torch.cuda.max_memory_reserved() / 1024**2
        print(f"Peak PyTorch CUDA memory: {peak_mib:.0f} MiB")
    print(f"Best Dice: {best_dice:.4f}; checkpoint: {best_path.relative_to(ROOT)}", flush=True)
    return best_dice


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a binary FIVES U-Net.")
    parser.add_argument("--run", default="unet_512", help="Name of the checkpoint and log.")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--crop", type=int, help="Train on random crops of this size.")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validate-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fit four training pairs.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    fit(UNet(args.channels), args.run, {"model": "unet", "channels": args.channels},
        size=args.size, crop=args.crop, epochs=args.epochs, batch_size=args.batch_size,
        validate_every=args.validate_every, smoke=args.smoke, resume=args.resume)


if __name__ == "__main__":
    main()
