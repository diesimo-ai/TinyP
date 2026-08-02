import pytest
import torch

from models import build
from tinyp import (apply_channel_sorting, channel_prune,
                   get_input_channel_importance, get_num_channels_to_keep)
from utils import count_macs_fallback, get_model_macs

CIFAR_INPUT = torch.randn(1, 3, 32, 32)


def _has_torchprofile() -> bool:
    try:
        import torchprofile  # noqa: F401
        return True
    except ImportError:
        return False


def test_channels_to_keep_rounds_like_the_lab():
    assert get_num_channels_to_keep(64, 0.3) == 45
    assert get_num_channels_to_keep(128, 0.3) == 90
    assert get_num_channels_to_keep(512, 0.3) == 358


def test_input_channel_importance_is_frobenius_norm():
    weight = torch.zeros(4, 3, 2, 2)
    weight[:, 1] = 1.0                        # channel 1 is the only nonzero
    importance = get_input_channel_importance(weight)
    assert importance.shape == (3,)
    assert importance[1] > importance[0] == importance[2] == 0


def test_sorting_is_an_exact_equivalence_transform():
    """Permuting conv/BN/next-conv together must not change model outputs."""
    model = build("vgg").eval()
    sorted_model = apply_channel_sorting(model, CIFAR_INPUT).eval()
    with torch.no_grad():
        assert torch.allclose(model(CIFAR_INPUT), sorted_model(CIFAR_INPUT),
                              atol=1e-5)


def test_channel_prune_shrinks_tensors_and_module_attributes():
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT)
    conv0 = pruned.backbone.conv0
    assert conv0.weight.shape[0] == 45
    assert conv0.out_channels == 45           # lab leaves this stale; TinyP fixes it
    assert pruned.backbone.bn0.num_features == 45
    assert pruned.backbone.conv1.in_channels == 45
    assert pruned.backbone.conv1.weight.shape[1] == 45


def test_channel_prune_leaves_last_conv_output_intact():
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT)
    assert pruned.backbone.conv7.out_channels == 512
    assert pruned.classifier.in_features == 512


def test_pruned_model_still_runs_and_keeps_output_shape():
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT).eval()
    with torch.no_grad():
        assert pruned(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_original_model_is_not_mutated():
    model = build("vgg")
    channel_prune(model, 0.3, example_input=CIFAR_INPUT)
    assert model.backbone.conv0.weight.shape[0] == 64


def test_pruned_weights_do_not_alias_the_original_storage(tmp_path):
    """The lab's `set_` on a slice leaves a view, so torch.save writes the
    full original storage. TinyP clones, making the reduction real on disk."""
    dense = build("vgg")
    pruned = channel_prune(dense, 0.3, example_input=CIFAR_INPUT)

    dense_path, pruned_path = tmp_path / "dense.pth", tmp_path / "pruned.pth"
    torch.save(dense.state_dict(), dense_path)
    torch.save(pruned.state_dict(), pruned_path)
    assert pruned_path.stat().st_size < dense_path.stat().st_size * 0.75


def test_fallback_mac_count_matches_analytic_values():
    """Conv+Linear-only MACs, derived analytically from the VGG architecture."""
    model = build("vgg")
    assert count_macs_fallback(model, CIFAR_INPUT) == 605_754_368
    pruned = channel_prune(model, 0.3, example_input=CIFAR_INPUT)
    assert count_macs_fallback(pruned, CIFAR_INPUT) == 305_097_920


@pytest.mark.skipif(not _has_torchprofile(), reason="torchprofile not installed")
def test_channel_prune_macs_equals_lab_golden():
    """Golden value asserted in MIT 6.5940 Lab 1, cell 81.

    Only reproducible with torchprofile, which traces BatchNorm and reduction
    ops at ATen level; the fallback counter sees conv/linear only.
    """
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT)
    assert get_model_macs(pruned, CIFAR_INPUT) == 305_388_064


def test_per_layer_ratios_are_accepted():
    ratios = [0.5] + [0.3] * 6
    pruned = channel_prune(build("vgg"), ratios, example_input=CIFAR_INPUT)
    assert pruned.backbone.conv0.out_channels == 32


def test_wrong_number_of_ratios_raises():
    with pytest.raises(ValueError, match="expected 7 ratios"):
        channel_prune(build("vgg"), [0.3, 0.3], example_input=CIFAR_INPUT)


def test_missing_example_input_raises():
    with pytest.raises(ValueError, match="example_input"):
        channel_prune(build("vgg"), 0.3, example_input=None)
