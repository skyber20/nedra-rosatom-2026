"""Small randomly initialized U-Net used only as a synthetic-training baseline."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
        )


class ContactNet(nn.Module):
    def __init__(self, base=12):
        super().__init__()
        self.base = base
        self.down = nn.ModuleList([Block(3, base), Block(base, base * 2),
                                   Block(base * 2, base * 4), Block(base * 4, base * 8)])
        self.up = nn.ModuleList([Block(base * 12, base * 4), Block(base * 6, base * 2),
                                 Block(base * 3, base)])
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for block, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)


def segmentation_loss(logits, target, valid):
    weights = torch.tensor(10.0, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weights, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    prob = torch.sigmoid(logits) * valid
    truth = target * valid
    axes = (1, 2, 3)
    dice = 1 - (2 * (prob * truth).sum(axes) + 1) / (prob.sum(axes) + truth.sum(axes) + 1)
    return bce + .5 * dice.mean()
