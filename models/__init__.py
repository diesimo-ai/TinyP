"""Architecture registry for offline model construction.

TinyP never downloads architectures at runtime. Register a model here, then
supply its weights from a local checkpoint via ``utils.load_model``.
"""
from typing import Callable, Dict

import torch.nn as nn

from .vgg import VGG

ARCH_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "vgg": VGG,
}


def build(arch: str, **kwargs) -> nn.Module:
    """Instantiate a registered architecture with random weights."""
    if arch not in ARCH_REGISTRY:
        raise KeyError(
            f"unknown architecture {arch!r}. Registered: {sorted(ARCH_REGISTRY)}"
        )
    return ARCH_REGISTRY[arch](**kwargs)
