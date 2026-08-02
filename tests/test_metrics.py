import pytest
import torch
import torch.nn as nn

from utils import (count_macs_fallback, get_model_macs, get_model_size,
                   get_model_sparsity, get_num_parameters, get_sparsity,
                   measure_latency)


def test_get_sparsity_counts_zeros():
    tensor = torch.tensor([0.0, 1.0, 0.0, 2.0])
    assert get_sparsity(tensor) == pytest.approx(0.5)


def test_get_model_sparsity_spans_all_params():
    model = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[0, 0] = 1.0
    assert get_model_sparsity(model) == pytest.approx(7 / 8)


def test_count_nonzero_only_shrinks_reported_size():
    model = nn.Linear(100, 100, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    assert get_num_parameters(model, count_nonzero_only=False) == 10_000
    assert get_num_parameters(model, count_nonzero_only=True) == 0
    assert get_model_size(model, data_width=32) == 10_000 * 32


def test_fallback_mac_counter_is_exact_for_conv():
    # out (1,8,4,4) * in_channels 3 * 3x3 kernel = 8*4*4*3*9 = 3456
    model = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
    assert count_macs_fallback(model, torch.randn(1, 3, 4, 4)) == 3456


def test_fallback_mac_counter_is_exact_for_linear():
    assert count_macs_fallback(nn.Linear(10, 5), torch.randn(1, 10)) == 50


def test_fallback_mac_counter_respects_groups():
    # depthwise: groups == in_channels, so in_channels // groups == 1
    model = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, bias=False)
    assert count_macs_fallback(model, torch.randn(1, 8, 4, 4)) == 8 * 4 * 4 * 1 * 9


def test_get_model_macs_agrees_with_fallback_within_one_percent():
    model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(16, 32, 3, padding=1))
    inputs = torch.randn(1, 3, 16, 16)
    assert get_model_macs(model, inputs) == pytest.approx(
        count_macs_fallback(model, inputs), rel=0.01)


def test_measure_latency_returns_positive_seconds():
    model = nn.Linear(64, 64)
    assert measure_latency(model, torch.randn(1, 64), n_warmup=2, n_test=5) > 0
