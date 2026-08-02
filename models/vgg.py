"""VGG-CIFAR10 reference architecture.

Verbatim from MIT 6.5940 Lab 1, cell 12. Kept unchanged so the lab's
pretrained checkpoint loads with strict=True.
"""
from collections import OrderedDict, defaultdict

import torch
import torch.nn as nn


class VGG(nn.Module):
    """8-conv VGG for 32x32 CIFAR-10 inputs. 9,228,362 parameters."""

    ARCH = [64, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        layers = []
        counts = defaultdict(int)

        def add(name: str, layer: nn.Module) -> None:
            layers.append((f"{name}{counts[name]}", layer))
            counts[name] += 1

        in_channels = 3
        for x in self.ARCH:
            if x != "M":
                # conv-bn-relu
                add("conv", nn.Conv2d(in_channels, x, 3, padding=1, bias=False))
                add("bn", nn.BatchNorm2d(x))
                add("relu", nn.ReLU(True))
                in_channels = x
            else:
                add("pool", nn.MaxPool2d(2))

        self.backbone = nn.Sequential(OrderedDict(layers))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)      # [N, 3, 32, 32] -> [N, 512, 2, 2]
        x = x.mean([2, 3])        # global average pool -> [N, 512]
        return self.classifier(x)
