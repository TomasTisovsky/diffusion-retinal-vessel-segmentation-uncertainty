"""Conditional diffusion model for vessel masks.

The forward process adds Gaussian noise to the reference mask scaled to [-1, 1].
A U-Net sees the noisy mask, the fundus image and the noise level, and predicts
v = alpha * noise - sigma * mask (Salimans and Ho, 2022). Different starting noise
gives different masks; their mean is the segmentation and their variance the
uncertainty (Wolleb et al., 2022).
"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def noise_level(time: Tensor, shift: float) -> tuple[Tensor, Tensor]:
    """Cosine schedule for time in [0, 1], returning alpha and sigma.

    shift < 0 adds more noise at every step. Large images need it, because
    neighbouring pixels let the network see through weak noise.
    """
    time = time.clamp(1e-3, 1 - 1e-3)
    log_snr = -2 * torch.log(torch.tan(math.pi * time / 2)) + shift
    return torch.sigmoid(log_snr).sqrt(), torch.sigmoid(-log_snr).sqrt()


class ResidualBlock(nn.Module):
    def __init__(self, source: int, target: int, embedding: int) -> None:
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, source), nn.SiLU(),
                                   nn.Conv2d(source, target, 3, padding=1))
        self.level = nn.Linear(embedding, 2 * target)
        self.norm = nn.GroupNorm(8, target)
        self.second = nn.Conv2d(target, target, 3, padding=1)
        self.skip = nn.Conv2d(source, target, 1) if source != target else nn.Identity()
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)

    def forward(self, features: Tensor, embedding: Tensor) -> Tensor:
        hidden = self.first(features)
        scale, offset = self.level(embedding)[:, :, None, None].chunk(2, 1)
        hidden = self.second(F.silu(self.norm(hidden) * (1 + scale) + offset))
        return hidden + self.skip(features)


class Attention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.project = nn.Conv2d(channels, 3 * channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        self.heads = max(channels // 64, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: Tensor) -> Tensor:
        batch, channels, height, width = features.shape
        parts = self.project(self.norm(features)).reshape(batch, 3, self.heads, -1, height * width)
        query, key, value = parts.transpose(-1, -2).unbind(1)
        mixed = F.scaled_dot_product_attention(query, key, value)
        return features + self.out(mixed.transpose(-1, -2).reshape(batch, channels, height, width))


class DenoisingUNet(nn.Module):
    def __init__(self, channels: int = 32, multipliers: tuple[int, ...] = (1, 2, 4, 4, 8),
                 blocks: int = 2, image_channels: int = 1) -> None:
        super().__init__()
        self.channels = channels
        embedding = 4 * channels
        self.embed = nn.Sequential(nn.Linear(channels, embedding), nn.SiLU(),
                                   nn.Linear(embedding, embedding), nn.SiLU())
        self.stem = nn.Conv2d(1 + image_channels, channels, 3, padding=1)
        widths = [channels * m for m in multipliers]
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        self.shrink, self.grow = nn.ModuleList(), nn.ModuleList()
        current, skips = channels, []
        for level, width in enumerate(widths):
            stage = nn.ModuleList()
            for _ in range(blocks):
                stage.append(ResidualBlock(current, width, embedding))
                current = width
                skips.append(width)
            self.down.append(stage)
            last = level == len(widths) - 1
            self.shrink.append(nn.Identity() if last
                               else nn.Conv2d(width, width, 3, stride=2, padding=1))
        self.middle = nn.ModuleList([ResidualBlock(current, current, embedding), Attention(current),
                                     ResidualBlock(current, current, embedding)])
        for level, width in reversed(list(enumerate(widths))):
            stage = nn.ModuleList()
            for _ in range(blocks):
                stage.append(ResidualBlock(current + skips.pop(), width, embedding))
                current = width
            self.up.append(stage)
            self.grow.append(nn.Identity() if level == 0 else nn.Conv2d(width, width, 3, padding=1))
        self.head = nn.Sequential(nn.GroupNorm(8, current), nn.SiLU(),
                                  nn.Conv2d(current, 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, noisy: Tensor, image: Tensor, time: Tensor) -> Tensor:
        half = self.channels // 2
        rates = torch.exp(-math.log(10000) * torch.arange(half, device=time.device) / half)
        angles = 1000 * time[:, None] * rates
        embedding = self.embed(torch.cat((angles.sin(), angles.cos()), 1))
        features = self.stem(torch.cat((noisy, 2 * image - 1), 1))
        skips = []
        for level, (stage, shrink) in enumerate(zip(self.down, self.shrink)):
            for block in stage:
                features = block(features, embedding)
                skips.append(features)
            features = shrink(features)
        first, attention, second = self.middle
        features = second(attention(first(features, embedding)), embedding)
        for level, (stage, grow) in enumerate(zip(self.up, self.grow)):
            for block in stage:
                features = block(torch.cat((features, skips.pop()), 1), embedding)
            if level < len(self.up) - 1:
                features = grow(F.interpolate(features, scale_factor=2.0, mode="nearest"))
        return self.head(features)


def diffusion_loss(model: nn.Module, image: Tensor, mask: Tensor, shift: float) -> Tensor:
    clean = 2 * mask - 1
    # Evenly spread times lower the variance of the loss.
    time = (torch.rand((), device=mask.device) + torch.arange(len(mask), device=mask.device)
            / len(mask)) % 1
    alpha, sigma = (v[:, None, None, None] for v in noise_level(time, shift))
    noise = torch.randn_like(clean)
    predicted = model(alpha * clean + sigma * noise, image, time)
    return F.mse_loss(predicted.float(), alpha * noise - sigma * clean)


@torch.no_grad()
def sample(model: nn.Module, image: Tensor, steps: int, shift: float,
           generator: torch.Generator | None = None) -> Tensor:
    """Draw one mask per image with DDIM, as values in [0, 1]."""
    current = torch.randn((len(image), 1, *image.shape[-2:]), device=image.device, generator=generator)
    times = torch.linspace(1, 0, steps + 1, device=image.device)
    for now, later in zip(times[:-1], times[1:]):
        alpha, sigma = noise_level(now, shift)
        with torch.autocast(image.device.type, enabled=image.device.type == "cuda"):
            v = model(current, image, now.expand(len(image)))
        v = v.float()
        clean = (alpha * current - sigma * v).clamp(-1, 1)
        noise = (current - alpha * clean) / sigma
        alpha, sigma = noise_level(later, shift)
        current = alpha * clean + sigma * noise
    return (clean + 1) / 2


@torch.no_grad()
def predict_with_uncertainty(model: nn.Module, image: Tensor, *, samples: int, steps: int,
                             shift: float, batch_size: int = 2, seed: int = 0) -> tuple[Tensor, Tensor]:
    """Return the mean mask and pixel variance over repeated samples of one image."""
    generator = torch.Generator(image.device).manual_seed(seed)
    drawn = []
    for start in range(0, samples, batch_size):
        count = min(batch_size, samples - start)
        drawn.append(sample(model, image.expand(count, -1, -1, -1), steps, shift, generator))
    drawn = torch.cat(drawn)
    return drawn.mean(0, keepdim=True), drawn.var(0, keepdim=True, unbiased=samples > 1)
