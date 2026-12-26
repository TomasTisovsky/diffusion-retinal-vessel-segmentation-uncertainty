import torch
from torch import Tensor, nn
from torch.nn import functional as F


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Binary vessel segmentation from a single FIVES image channel."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        widths = [base_channels * 2**level for level in range(4)]
        self.encoder = nn.ModuleList(
            double_conv(source, target)
            for source, target in zip([1, *widths[:-1]], widths)
        )
        self.pool = nn.MaxPool2d(2)
        self.decoder = nn.ModuleList(
            double_conv(source + target, target)
            for source, target in zip(reversed(widths[1:]), reversed(widths[:-1]))
        )
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, image: Tensor) -> Tensor:
        skips = []
        features = image
        for block in self.encoder[:-1]:
            features = block(features)
            skips.append(features)
            features = self.pool(features)
        features = self.encoder[-1](features)

        for block, skip in zip(self.decoder, reversed(skips)):
            features = F.interpolate(
                features, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            features = block(torch.cat((features, skip), dim=1))
        return self.head(features)
