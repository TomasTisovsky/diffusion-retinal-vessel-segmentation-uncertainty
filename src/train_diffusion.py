"""Train and evaluate the conditional diffusion model on FIVES."""
import argparse
import copy
import csv
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import load_fives_datasets
from .diffusion import DenoisingUNet, diffusion_loss, predict_with_uncertainty
from .train_unet import ROOT


@torch.no_grad()
def validation_dice(model, dataset, device, config, count: int, samples: int, steps: int) -> float:
    scores = []
    for index in np.linspace(0, len(dataset) - 1, min(count, len(dataset))).astype(int):
        image, mask = dataset[index]
        mean, _ = predict_with_uncertainty(model, image[None].to(device), samples=samples,
                                           steps=steps, shift=config["shift"])
        prediction, mask = mean[0].cpu() > 0.5, mask > 0
        total = prediction.sum() + mask.sum()
        scores.append(float(2 * (prediction & mask).sum() / total) if total else 1.0)
    return float(np.mean(scores))


def train(args) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = args.run + ("_smoke" if args.smoke else "")
    best_path = ROOT / "checkpoints" / f"{run}.pt"
    last_path = ROOT / "checkpoints" / f"{run}_last.pt"
    log_path = ROOT / "outputs" / "training" / f"{run}.csv"
    if best_path.exists() and not (args.resume or args.smoke):
        raise FileExistsError(f"{best_path} exists. Use --resume or another --run name.")
    best_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    config = {"model": "diffusion", "channels": args.channels, "multipliers": list(args.multipliers),
              "size": args.size, "crop": args.crop, "shift": args.shift, "steps": args.steps}

    datasets = load_fives_datasets(size=(args.size, args.size))
    training, validation = datasets["train"], datasets["val"]
    if args.smoke:
        training.pairs = training.pairs[:4]
        validation.pairs = training.pairs
    training.preload()
    validation.preload()
    if args.crop or not args.smoke:
        training.for_training(args.crop)
    batches = DataLoader(training, batch_size=args.batch_size, shuffle=True, drop_last=True,
                         pin_memory=True)

    model = DenoisingUNet(args.channels, tuple(args.multipliers)).to(device)
    average = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    step, best = 0, -1.0
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
    else:
        with log_path.open("w", newline="") as file:
            csv.writer(file).writerow(["step", "loss", "val_dice", "seconds"])
    print(f"{run}: {device}, train {len(training)}, "
          f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)

    began, losses = time.time(), []
    model.train()
    while step < args.steps_total:
        for image, mask in batches:
            image, mask = image.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            rate = args.learning_rate * min(1, (step + 1) / args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = diffusion_loss(model, image, mask, args.shift)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            decay = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for slow, fast in zip(average.parameters(), model.parameters()):
                    slow.lerp_(fast, 1 - decay)
            losses.append(loss.detach())
            if step % args.validate_every == 0 or step >= args.steps_total:
                mean_loss = torch.stack(losses).mean().item()
                losses = []
                if not np.isfinite(mean_loss):
                    raise RuntimeError(f"Loss is not finite at step {step}.")
                dice = validation_dice(average, validation, device, config, args.val_images,
                                       args.val_samples, args.steps)
                with log_path.open("a", newline="") as file:
                    csv.writer(file).writerow([step, f"{mean_loss:.6f}", f"{dice:.5f}",
                                               f"{time.time() - began:.0f}"])
                print(f"step {step} | loss {mean_loss:.4f} | Dice {dice:.4f} "
                      f"| {time.time() - began:.0f} s", flush=True)
                if dice > best:
                    best = dice
                    torch.save({"model_state_dict": average.state_dict(), "step": step,
                                "dice": dice, "config": config}, best_path)
                torch.save({"model": model.state_dict(), "average": average.state_dict(),
                            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                            "step": step, "best": best}, last_path)
            if step >= args.steps_total:
                break
    if device.type == "cuda":
        print(f"Peak CUDA memory: {torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB")
    print(f"Best Dice: {best:.4f}; checkpoint: {best_path.relative_to(ROOT)}", flush=True)


def evaluate(args) -> None:
    from .evaluation import evaluate_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ROOT / "checkpoints" / f"{args.run}.pt", map_location="cpu",
                            weights_only=True)
    config = checkpoint["config"]
    model = DenoisingUNet(config["channels"], tuple(config["multipliers"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)

    def predict(image):
        return predict_with_uncertainty(model, image.to(device), samples=args.samples,
                                        steps=args.steps, shift=config["shift"],
                                        batch_size=args.batch_size)

    evaluate_model(predict, f"{args.run}_{args.samples}x{args.steps}", args.split,
                   size=config["size"], limit=args.limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--run", default="diffusion_512")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--crop", type=int, help="Train on random crops of this size.")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 2, 4, 4, 8])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--shift", type=float, default=-2.0)
    parser.add_argument("--steps-total", type=int, default=40000, help="Training steps.")
    parser.add_argument("--steps", type=int, default=20, help="DDIM sampling steps.")
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--val-images", type=int, default=24)
    parser.add_argument("--val-samples", type=int, default=2)
    parser.add_argument("--samples", type=int, default=10, help="Masks per image in evaluation.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fit four training pairs.")
    args = parser.parse_args()
    (train if args.action == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
