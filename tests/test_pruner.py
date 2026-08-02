import pytest
import torch
import torch.nn as nn

from models import build
from tinyp import Pruner
from utils import get_sparsity


def _tiny_model():
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8 * 4 * 4, 10),
    )


def test_layer_scope_hits_target_per_layer():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.5, method="magnitude")
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            assert get_sparsity(module.weight) == pytest.approx(0.5, abs=0.02)


def test_global_scope_hits_target_overall_not_per_layer():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.5, method="magnitude", scope="global")
    weights = torch.cat([m.weight.flatten() for m in model.modules()
                         if isinstance(m, (nn.Conv2d, nn.Linear))])
    assert get_sparsity(weights) == pytest.approx(0.5, abs=0.02)


def test_sparsity_dict_overrides_uniform_sparsity():
    model = build("vgg")
    pruner = Pruner(model)
    pruner.prune(sparsity=0.0, method="magnitude",
                 sparsity_dict={"backbone.conv7.weight": 0.9})
    assert get_sparsity(model.backbone.conv7.weight) == pytest.approx(0.9, abs=0.01)
    assert get_sparsity(model.backbone.conv0.weight) == pytest.approx(0.0, abs=0.01)


def test_exclude_skips_named_modules():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.9, method="magnitude", exclude=("3",))
    assert get_sparsity(model[3].weight) == pytest.approx(0.0, abs=0.01)
    assert get_sparsity(model[0].weight) == pytest.approx(0.9, abs=0.03)


def test_layer_types_filter_restricts_what_is_pruned():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.9, method="magnitude", layer_types=("Linear",))
    assert get_sparsity(model[0].weight) == pytest.approx(0.0, abs=0.01)
    assert get_sparsity(model[3].weight) == pytest.approx(0.9, abs=0.02)


def test_masks_are_recorded_for_pruned_params():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    assert set(pruner.masks) == {"0.weight", "3.weight"}
    assert pruner.masks["0.weight"].dtype == torch.bool


def test_apply_restores_sparsity_after_weights_are_disturbed():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    with torch.no_grad():
        model[0].weight.add_(1.0)          # resurrect every pruned weight
    assert get_sparsity(model[0].weight) < 0.1
    pruner.apply()
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)


def test_masks_survive_optimizer_steps_when_attached():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    pruner.attach()

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(2, 3, 4, 4)).sum().backward()
        optimizer.step()

    model(torch.randn(2, 3, 4, 4))         # forward_pre_hook re-asserts masks
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)


def test_detach_removes_hooks():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    pruner.attach()
    pruner.detach()
    with torch.no_grad():
        model[0].weight.add_(1.0)
    model(torch.randn(2, 3, 4, 4))
    assert get_sparsity(model[0].weight) < 0.1


def test_structured_mask_zeroes_whole_channels_without_resizing():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.5, method="structured_mask")
    assert model[0].weight.shape[0] == 8            # shape unchanged
    dead = [int(c.count_nonzero()) == 0 for c in model[0].weight]
    assert sum(dead) == 4                           # half the filters are zero


def test_summary_reports_one_row_per_pruned_layer():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    rows = pruner.summary()
    assert len(rows) == 2
    assert {"name", "shape", "sparsity", "nonzeros"} <= set(rows[0])


def test_export_writes_a_loadable_state_dict(tmp_path):
    model = build("vgg")
    pruner = Pruner(model)
    pruner.prune(sparsity=0.9, method="magnitude")
    path = tmp_path / "pruned.pth"
    pruner.export(str(path), model)

    reloaded = build("vgg")
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    assert get_sparsity(reloaded.backbone.conv0.weight) == pytest.approx(0.9, abs=0.02)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="Supported methods"):
        Pruner(_tiny_model()).prune(method="nonsense")


def test_unknown_scope_raises():
    with pytest.raises(ValueError, match="scope must be"):
        Pruner(_tiny_model()).prune(scope="sideways")


def test_lottery_ticket_is_an_explicit_stub():
    with pytest.raises(NotImplementedError, match="iterative magnitude"):
        Pruner(_tiny_model()).prune(method="lottery_ticket")


def test_masks_follow_the_model_across_devices():
    """Regression: masks are allocated at prune time (CPU) but fine-tuning
    runs on the accelerator, so apply() must migrate them."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    model = _tiny_model()                       # pruned on CPU
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")

    model.cuda()                                # fine-tuning moves it
    with torch.no_grad():
        model[0].weight.add_(1.0)
    pruner.apply()                              # must not raise
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)
    assert pruner.masks["0.weight"].is_cuda     # cached after migration


def test_finetune_end_to_end_on_accelerator():
    """The exact path that failed: prune on CPU, evaluate, then fine-tune."""
    from torch.utils.data import DataLoader, TensorDataset

    from train import evaluate, finetune

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = DataLoader(
        TensorDataset(torch.randn(16, 3, 4, 4), torch.randint(0, 2, (16,))),
        batch_size=8)

    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    evaluate(model, loader, device=device, verbose=False)
    finetune(model, loader, epochs=1, pruner=pruner, device=device,
             test_loader=loader)
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)
