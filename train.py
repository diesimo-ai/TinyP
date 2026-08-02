"""Sparsity-aware training helpers for TinyP.

Adapted from MIT 6.5940 Lab 1, cells 13, 14 and 72. Device-agnostic: the lab
hardcodes ``.cuda()``.

Pruning without fine-tuning leaves accuracy on the floor — 30% channel pruning
costs the lab's VGG most of its accuracy until it is retrained. The catch is
that a plain training loop resurrects pruned weights on the first optimizer
step, so the mask has to be re-asserted after every step.
"""
import copy
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def _resolve_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model: nn.Module, dataloader: DataLoader,
             device: Optional[str] = None, verbose: bool = True) -> float:
    """Top-1 accuracy in percent. Adapted from MIT 6.5940 Lab 1, cell 14.

    The device move deliberately happens *outside* ``inference_mode``: tensors
    allocated inside it are inference tensors, which autograd refuses to track,
    so moving a model there would quietly make it untrainable and fine-tuning
    would fail later with an error pointing at the wrong place.
    """
    resolved = _resolve_device(device)
    model.to(resolved).eval()

    num_samples, num_correct = 0, 0
    with torch.inference_mode():
        for inputs, targets in tqdm(dataloader, desc="eval", leave=False,
                                    disable=not verbose):
            inputs, targets = inputs.to(resolved), targets.to(resolved)
            predictions = model(inputs).argmax(dim=1)
            num_samples += targets.size(0)
            num_correct += (predictions == targets).sum().item()

    return num_correct / num_samples * 100


def train_one_epoch(model: nn.Module, dataloader: DataLoader,
                    criterion: nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler, device: Optional[str] = None,
                    callbacks: Optional[Sequence[Callable[[], None]]] = None
                    ) -> None:
    """One training pass. Adapted from MIT 6.5940 Lab 1, cell 13.

    ``callbacks`` run after every optimizer step — this is where the pruning
    mask gets re-asserted so gradients cannot resurrect pruned weights.
    """
    resolved = _resolve_device(device)
    model.to(resolved).train()

    for inputs, targets in tqdm(dataloader, desc="train", leave=False):
        inputs, targets = inputs.to(resolved), targets.to(resolved)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        for callback in (callbacks or ()):
            callback()


def finetune(model: nn.Module, dataloader: DataLoader, epochs: int = 5,
             lr: float = 0.01, pruner=None, device: Optional[str] = None,
             test_loader: Optional[DataLoader] = None,
             momentum: float = 0.9, weight_decay: float = 1e-4
             ) -> Tuple[nn.Module, float]:
    """Recover accuracy after pruning, keeping the model sparse throughout.

    Adapted from MIT 6.5940 Lab 1, cell 72. Loads the best checkpoint back into
    ``model`` before returning.

    Args:
        model: the pruned model.
        dataloader: training data.
        epochs: fine-tuning epochs.
        lr: initial SGD learning rate, cosine-annealed to zero.
        pruner: if given, its masks are re-asserted after every optimizer step.
        device: defaults to CUDA when available.
        test_loader: evaluated each epoch; falls back to ``dataloader``.

    Returns:
        ``(model, best_accuracy)``
    """
    resolved = _resolve_device(device)
    test_loader = test_loader or dataloader

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                                weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss()

    callbacks = [lambda: pruner.apply(model)] if pruner is not None else None

    best_accuracy = 0.0
    best_checkpoint = copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        train_one_epoch(model, dataloader, criterion, optimizer, scheduler,
                        device=resolved, callbacks=callbacks)
        accuracy = evaluate(model, test_loader, device=resolved, verbose=False)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_checkpoint = copy.deepcopy(model.state_dict())
        print(f"    Epoch {epoch + 1} Accuracy {accuracy:.2f}% / "
              f"Best {best_accuracy:.2f}%")

    model.load_state_dict(best_checkpoint)
    return model, best_accuracy
