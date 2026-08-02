import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from tinyp import Pruner
from train import evaluate, finetune
from utils import get_sparsity


def _loader(n: int = 16) -> DataLoader:
    inputs = torch.randn(n, 3, 4, 4)
    targets = torch.randint(0, 2, (n,))
    return DataLoader(TensorDataset(inputs, targets), batch_size=8)


def _model():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Flatten(),
                         nn.Linear(4 * 4 * 4, 2))


def test_evaluate_returns_a_percentage():
    accuracy = evaluate(_model(), _loader(), device="cpu", verbose=False)
    assert 0.0 <= accuracy <= 100.0


def test_finetune_preserves_sparsity_when_given_a_pruner():
    model = _model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    finetune(model, _loader(), epochs=2, lr=0.1, pruner=pruner,
             device="cpu", test_loader=_loader())
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)


def test_finetune_without_a_pruner_lets_weights_move():
    """Without mask re-assertion, gradient updates resurrect pruned weights."""
    model = _model()
    Pruner(model).prune(sparsity=0.5, method="magnitude")
    finetune(model, _loader(), epochs=2, lr=0.5, device="cpu",
             test_loader=_loader())
    assert get_sparsity(model[0].weight) < 0.5


def test_finetune_returns_model_and_best_accuracy():
    model, best = finetune(_model(), _loader(), epochs=1, device="cpu",
                           test_loader=_loader())
    assert isinstance(model, nn.Module)
    assert 0.0 <= best <= 100.0


def test_evaluate_does_not_make_the_model_untrainable():
    """Regression: model.to() inside inference_mode creates inference tensors,
    which autograd refuses to track — fine-tuning then fails far from the cause."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _model()                          # starts on CPU
    evaluate(model, _loader(), device=device, verbose=False)

    # Any training step after evaluation must still work.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = torch.randn(2, 3, 4, 4).to(device)
    loss = model(inputs).sum()
    loss.backward()
    optimizer.step()
    assert model[0].weight.grad is not None


def test_get_classification_does_not_make_the_model_untrainable():
    from utils import get_classification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _model()
    get_classification(model, torch.randn(2, 3, 4, 4), topk=2, device=device)
    model(torch.randn(2, 3, 4, 4).to(device)).sum().backward()
    assert model[0].weight.grad is not None
