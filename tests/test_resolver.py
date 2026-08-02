import pytest
import torch
import torch.nn as nn

from models import build
from tinyp import (UnsupportedTopologyError, _resolve_conv_chain,
                   _trace_execution_order)

CIFAR_INPUT = torch.randn(1, 3, 32, 32)


def test_trace_returns_modules_in_dataflow_order():
    traced = _trace_execution_order(build("vgg"), CIFAR_INPUT)
    names = [name for name, _module in traced]
    assert names[0] == "backbone.conv0"
    assert names[1] == "backbone.bn0"
    assert names[-1] == "classifier"


def test_resolves_vgg_into_eight_conv_bn_pairs():
    chain = _resolve_conv_chain(build("vgg"), CIFAR_INPUT)
    assert len(chain) == 8
    for conv, bn in chain:
        assert isinstance(conv, nn.Conv2d)
        assert isinstance(bn, nn.BatchNorm2d)
        assert bn.num_features == conv.out_channels


def test_rejects_residual_topology():
    """A ResNet's `out += identity` makes conv resizing unsafe."""
    import torchvision

    model = torchvision.models.resnet18(weights=None)
    with pytest.raises(UnsupportedTopologyError, match="residual|branch"):
        _resolve_conv_chain(model, torch.randn(1, 3, 224, 224))


def test_rejects_depthwise_convolutions():
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False), nn.BatchNorm2d(8),
    )
    with pytest.raises(UnsupportedTopologyError, match="grouped|depthwise"):
        _resolve_conv_chain(model, torch.randn(1, 3, 8, 8))


def test_rejects_reused_modules():
    class Reused(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, x):
            return self.conv(self.conv(x))

    with pytest.raises(UnsupportedTopologyError, match="more than once"):
        _resolve_conv_chain(Reused(), torch.randn(1, 3, 8, 8))


def test_rejects_single_conv_models():
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
    with pytest.raises(UnsupportedTopologyError, match="at least two"):
        _resolve_conv_chain(model, torch.randn(1, 3, 8, 8))


def test_accepts_convs_without_batchnorm():
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1),
    )
    chain = _resolve_conv_chain(model, torch.randn(1, 3, 8, 8))
    assert len(chain) == 2
    assert chain[0][1] is None


def test_trace_leaves_training_mode_unchanged():
    model = build("vgg")
    model.train()
    _trace_execution_order(model, CIFAR_INPUT)
    assert model.training is True


def test_trace_moves_example_input_to_the_model_device():
    """A CPU example_input against a CUDA model must not raise."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    model = build("vgg").cuda()
    chain = _resolve_conv_chain(model, torch.randn(1, 3, 32, 32))  # CPU input
    assert len(chain) == 8
