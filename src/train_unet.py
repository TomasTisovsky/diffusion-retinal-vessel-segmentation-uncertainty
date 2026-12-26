import argparse
from pathlib import Path

import torch
from torch import Tensor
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
def evaluate(model: UNet, batches: DataLoader, device: torch.device) -> tuple[float, float]:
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


@torch.inference_mode()
def save_preview(model, samples, device, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    figure, axes = plt.subplots(len(samples), 3, figsize=(8, 10), layout="constrained")
    for row, (image, mask) in zip(axes, samples):
        prediction = (model(image.unsqueeze(0).to(device))[0, 0] > 0).cpu()
        for axis, pixels, title in zip(
            row, (image[0], mask[0], prediction), ("Input", "Reference", "Prediction")
        ):
            axis.imshow(pixels, cmap="gray", vmin=0, vmax=1)
            axis.set_title(title)
            axis.axis("off")
    figure.savefig(output, dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a binary FIVES U-Net.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--smoke", action="store_true", help="Fit four training pairs.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = load_fives_datasets()
    training = datasets["train"]
    validation = datasets["val"]
    if args.smoke:
        training = [training[index] for index in range(4)]
        validation = training

    train_batches = DataLoader(training, batch_size=1, shuffle=True)
    eval_batches = DataLoader(validation, batch_size=1)
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    run = "unet_smoke" if args.smoke else "unet"
    checkpoint = ROOT / "checkpoints" / f"{run}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; train: {len(training)}; evaluation: {len(validation)}", flush=True)

    if args.smoke:
        initial_dice, _ = evaluate(model, eval_batches, device)
        print(f"Initial training subset Dice: {initial_dice:.4f}", flush=True)

    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for images, masks in train_batches:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = segmentation_loss(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()

        dice, sensitivity = evaluate(model, eval_batches, device)
        print(
            f"Epoch {epoch:02d} | loss {loss_sum.item() / len(train_batches):.4f} "
            f"| Dice {dice:.4f} | sensitivity {sensitivity:.4f}",
            flush=True,
        )
        if dice > best_dice:
            best_dice = dice
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "dice": dice},
                checkpoint,
            )

    if args.smoke:
        output = ROOT / "outputs" / run / "comparison.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        save_preview(model, training, device, output)

    if device.type == "cuda":
        peak_mib = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Peak PyTorch CUDA memory: {peak_mib:.0f} MiB")
    print(f"Best Dice: {best_dice:.4f}; checkpoint: {checkpoint.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
