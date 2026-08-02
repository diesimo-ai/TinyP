import pytest
import torch

from models import build
from utils import get_classification, load_model


def test_loads_registered_arch_with_checkpoint(tmp_path):
    reference = build("vgg")
    checkpoint = tmp_path / "vgg.pth"
    torch.save({"state_dict": reference.state_dict()}, checkpoint)

    model, aux = load_model(str(checkpoint), arch="vgg")
    assert aux is None
    assert torch.equal(model.backbone.conv0.weight,
                       reference.backbone.conv0.weight)


def test_loads_bare_state_dict_without_wrapper_key(tmp_path):
    reference = build("vgg")
    checkpoint = tmp_path / "bare.pth"
    torch.save(reference.state_dict(), checkpoint)
    model, _ = load_model(str(checkpoint), arch="vgg")
    assert torch.equal(model.classifier.weight, reference.classifier.weight)


def test_arch_without_checkpoint_returns_random_weights():
    model, _ = load_model(None, arch="vgg")
    assert model.backbone.conv0.weight.shape == (64, 3, 3, 3)


def test_missing_checkpoint_raises_with_a_download_hint():
    with pytest.raises(FileNotFoundError, match="fetch_assets"):
        load_model("./models/does-not-exist.pth", arch="vgg")


def test_no_arch_and_no_path_raises():
    with pytest.raises(ValueError, match="arch"):
        load_model(None, arch=None)


def test_get_classification_returns_topk_indices():
    predictions = get_classification(build("vgg"), torch.randn(2, 3, 32, 32),
                                     topk=3)
    assert len(predictions) == 2
    assert all(len(row) == 3 for row in predictions)
    assert all(0 <= index < 10 for row in predictions for index in row)
