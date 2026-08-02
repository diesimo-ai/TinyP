import pytest
import torch
import torch.nn as nn

from models import ARCH_REGISTRY, build


def test_vgg_is_registered():
    assert "vgg" in ARCH_REGISTRY


def test_vgg_param_count_matches_lab():
    """Golden value for the lab's VGG-CIFAR10 architecture."""
    assert sum(p.numel() for p in build("vgg").parameters()) == 9_228_362


def test_vgg_forward_shape():
    assert build("vgg")(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_vgg_backbone_has_eight_convs():
    convs = [m for m in build("vgg").backbone if isinstance(m, nn.Conv2d)]
    assert len(convs) == 8


def test_build_rejects_unknown_arch():
    with pytest.raises(KeyError, match="unknown"):
        build("unknown")
