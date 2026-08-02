import pytest

from examples import build_parser


def test_parser_exposes_the_documented_flags():
    args = build_parser().parse_args([
        "--model_path", "./models/vgg-cifar10/vgg.cifar.pretrained.pth",
        "--arch", "vgg", "--sparsity", "0.9", "--method", "magnitude",
        "--test_inference", "--pruned_path", "./pruned_model",
    ])
    assert args.sparsity == 0.9
    assert args.method == "magnitude"
    assert args.test_inference is True
    assert args.pruned_path == "./pruned_model"


def test_parser_defaults_match_the_readme():
    args = build_parser().parse_args([])
    assert args.sparsity == 0.9
    assert args.method == "magnitude"
    assert args.arch == "vgg"
    assert args.scope == "layer"
    assert args.finetune_epochs == 0


def test_parser_rejects_unknown_method():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--method", "nonsense"])


def test_parser_rejects_unknown_scope():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--scope", "sideways"])
