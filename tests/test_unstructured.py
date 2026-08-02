import pytest
import torch

from tinyp import fine_grained_prune
from utils import get_sparsity

# Golden vectors from MIT 6.5940 Lab 1, cell 18.
LAB_TENSOR = torch.tensor([
    [-0.46, -0.40, 0.39, 0.19, 0.37],
    [0.00, 0.40, 0.17, -0.15, 0.16],
    [-0.20, -0.23, 0.36, 0.25, 0.03],
    [0.24, 0.41, 0.07, 0.13, -0.15],
    [0.48, -0.09, -0.36, 0.12, 0.45],
])
LAB_MASK = torch.tensor([
    [True, True, False, False, False],
    [False, True, False, False, False],
    [False, False, False, False, False],
    [False, True, False, False, False],
    [True, False, False, False, True],
])


def test_matches_lab_golden_mask():
    """Refactor guard: the port must reproduce the notebook's mask exactly."""
    mask = fine_grained_prune(LAB_TENSOR.clone(), sparsity=0.75)
    assert torch.equal(mask, LAB_MASK)


def test_zeroes_tensor_in_place():
    tensor = LAB_TENSOR.clone()
    fine_grained_prune(tensor, sparsity=0.75)
    assert get_sparsity(tensor) == pytest.approx(0.76, abs=0.01)


def test_sparsity_one_zeroes_everything():
    tensor = torch.randn(10, 10)
    mask = fine_grained_prune(tensor, sparsity=1.0)
    assert tensor.count_nonzero() == 0
    assert mask.count_nonzero() == 0


def test_sparsity_zero_is_a_no_op():
    tensor = torch.randn(10, 10)
    original = tensor.clone()
    mask = fine_grained_prune(tensor, sparsity=0.0)
    assert torch.equal(tensor, original)
    assert bool(mask.all())


def test_sparsity_is_clamped_to_unit_interval():
    tensor = torch.randn(4, 4)
    assert bool(fine_grained_prune(tensor.clone(), sparsity=-1.0).all())
    assert fine_grained_prune(tensor.clone(), sparsity=2.0).count_nonzero() == 0


def test_keeps_largest_magnitude_weights():
    tensor = torch.tensor([[0.1, -0.9, 0.2, 0.8]])
    mask = fine_grained_prune(tensor.clone(), sparsity=0.5)
    assert torch.equal(mask, torch.tensor([[False, True, False, True]]))


def test_returns_a_boolean_mask():
    assert fine_grained_prune(torch.randn(4, 4), sparsity=0.5).dtype == torch.bool
