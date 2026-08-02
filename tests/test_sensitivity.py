import torch
import torch.nn as nn

from tinyp import Pruner


def _model():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Flatten(),
                         nn.Linear(4 * 4 * 4, 2))


def test_scan_returns_a_curve_per_layer():
    pruner = Pruner(_model())
    sparsities, curves = pruner.sensitivity_scan(
        eval_fn=lambda m: 100.0, scan_start=0.4, scan_end=0.8, step=0.2,
        verbose=False)
    assert len(sparsities) == 2
    assert set(curves) == {"0.weight", "2.weight"}
    assert all(len(values) == 2 for values in curves.values())


def test_scan_restores_weights_afterwards():
    model = _model()
    before = model[0].weight.detach().clone()
    Pruner(model).sensitivity_scan(eval_fn=lambda m: 0.0, scan_start=0.5,
                                   scan_end=0.9, step=0.2, verbose=False)
    assert torch.equal(model[0].weight, before)


def test_scan_records_the_accuracy_the_eval_fn_returns():
    calls = []

    def fake_eval(model):
        calls.append(1)
        return float(len(calls))

    _, curves = Pruner(_model()).sensitivity_scan(
        eval_fn=fake_eval, scan_start=0.5, scan_end=0.7, step=0.1, verbose=False)
    assert curves["0.weight"] == [1.0, 2.0]


def test_scan_actually_prunes_during_evaluation():
    """The eval_fn must see a sparse model, not the dense one."""
    from utils import get_sparsity

    observed = []
    Pruner(_model()).sensitivity_scan(
        eval_fn=lambda m: observed.append(get_sparsity(m[0].weight)) or 0.0,
        scan_start=0.5, scan_end=0.7, step=0.1, verbose=False)
    assert observed[0] > 0.4
