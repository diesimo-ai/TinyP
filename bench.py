"""Benchmark a model before and after pruning.

Reports two size metrics because TinyP's two pruning families compress
differently: unstructured pruning shrinks only the nonzero count, while
structured pruning shrinks the tensors themselves. Collapsing them into one
number would either hide unstructured pruning's compression or imply a speedup
it does not deliver.

Usage:
    python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \\
        --arch vgg --method magnitude --sparsity 0.9 --eval
"""
import argparse
import copy
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from utils import (MiB, get_model_macs, get_model_size, get_model_sparsity,
                   get_num_parameters, load_model, measure_latency,
                   setup_logging)


def profile_model(model: nn.Module, dummy_input: torch.Tensor,
                  device: str = "cpu",
                  eval_fn: Optional[Callable[[nn.Module], float]] = None,
                  n_warmup: int = 20, n_test: int = 100) -> Dict[str, float]:
    """Measure sparsity, size, MACs and latency for one model."""
    model = model.to(device).eval()
    dummy_input = dummy_input.to(device)
    return {
        "sparsity": get_model_sparsity(model),
        "params": get_num_parameters(model),
        "size_dense_mib": get_model_size(model, count_nonzero_only=False) / MiB,
        "size_nonzero_mib": get_model_size(model, count_nonzero_only=True) / MiB,
        "macs": get_model_macs(model, dummy_input),
        "latency_ms": measure_latency(model, dummy_input, n_warmup, n_test) * 1000,
        "accuracy": eval_fn(model) if eval_fn else None,
    }


# label, stats key, formatter, whether a reduction ratio is meaningful
_ROWS = [
    ("Sparsity",       "sparsity",         lambda v: f"{v * 100:.2f}%",  False),
    ("Params",         "params",           lambda v: f"{v / 1e6:.2f} M", True),
    ("Size (dense)",   "size_dense_mib",   lambda v: f"{v:.2f} MiB",     True),
    ("Size (nonzero)", "size_nonzero_mib", lambda v: f"{v:.2f} MiB",     True),
    ("MACs",           "macs",             lambda v: f"{v / 1e6:.0f} M", True),
    ("Latency",        "latency_ms",       lambda v: f"{v:.2f} ms",      True),
    ("Accuracy",       "accuracy",         lambda v: f"{v:.2f}%",        False),
]


def compare(original: Dict[str, float], pruned: Dict[str, float]) -> str:
    """Render the original-vs-pruned comparison table."""
    template = "{:<16} {:<16} {:<16} {:<16}"
    lines = [template.format("", "Original", "Pruned", "Reduction"),
             "-" * 64]
    for label, key, formatter, show_ratio in _ROWS:
        before, after = original.get(key), pruned.get(key)
        if before is None and after is None:
            continue
        ratio = "-"
        if show_ratio and before and after:
            ratio = f"{before / after:.2f}x"
        lines.append(template.format(
            label,
            formatter(before) if before is not None else "-",
            formatter(after) if after is not None else "-",
            ratio,
        ))
    return "\n".join(lines)


def _cifar10_eval_fn(data_dir: str) -> Callable[[nn.Module], float]:
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor

    from train import evaluate

    test_set = CIFAR10(root=data_dir, train=False, download=False,
                       transform=ToTensor())
    loader = DataLoader(test_set, batch_size=256, num_workers=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return lambda model: evaluate(model, loader, device=device, verbose=False)


def main(args) -> None:
    from tinyp import Pruner

    logger = setup_logging("benchmark", args.log_dir)
    logger.info("Benchmark: model=%s method=%s sparsity=%.2f",
                args.model_path, args.method, args.sparsity)

    model, _aux = load_model(args.model_path, arch=args.arch)
    dummy_input = torch.randn(1, *[int(d) for d in args.input_shape.split(",")])
    eval_fn = _cifar10_eval_fn(args.data_dir) if args.eval else None

    print("\nProfiling original model...")
    original_stats = profile_model(model, dummy_input, args.device, eval_fn)

    print(f"Pruning with {args.method} at sparsity={args.sparsity}...")
    # eval_fn moves the model to the accelerator; bring it back so the pruned
    # copy starts from the same device the benchmark reports on.
    pruner = Pruner(copy.deepcopy(model).to(args.device))
    pruned = pruner.prune(sparsity=args.sparsity, method=args.method,
                          example_input=dummy_input)

    print("Profiling pruned model...")
    pruned_stats = profile_model(pruned, dummy_input, args.device, eval_fn)

    # setup_logging attaches a StreamHandler, so logger.info already reaches
    # the console; printing as well would duplicate the whole table.
    logger.info("\n%s", compare(original_stats, pruned_stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark original vs pruned models")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a local checkpoint")
    parser.add_argument("--arch", type=str, default="vgg",
                        help="Registered architecture name")
    parser.add_argument("--method", type=str, default="magnitude",
                        choices=["magnitude", "structured_conv", "structured_mask"])
    parser.add_argument("--sparsity", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for latency measurement (cpu simulates edge)")
    parser.add_argument("--input_shape", type=str, default="3,32,32")
    parser.add_argument("--eval", action="store_true",
                        help="Also measure CIFAR-10 top-1 accuracy")
    parser.add_argument("--data_dir", type=str, default="data/cifar10")
    parser.add_argument("--log_dir", type=str, default="logs")
    main(parser.parse_args())
