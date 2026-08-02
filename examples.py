"""TinyP CLI — prune a local model, optionally fine-tune, and export it.

    python examples.py \\
        --model_path ./models/vgg-cifar10/vgg.cifar.pretrained.pth \\
        --arch vgg --sparsity 0.9 --method magnitude \\
        --test_inference --pruned_path ./pruned_model.pth
"""
import argparse

import torch

from tinyp import Pruner
from utils import (MiB, get_classification, get_model_size, get_model_sparsity,
                   load_model, setup_logging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prune PyTorch models")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a local checkpoint or HF model directory")
    parser.add_argument("--arch", type=str, default="vgg",
                        help="Registered architecture name")
    parser.add_argument("--sparsity", type=float, default=0.9,
                        help="Target sparsity, e.g. 0.9 prunes 90%%")
    parser.add_argument("--method", type=str, default="magnitude",
                        choices=["magnitude", "structured_conv",
                                 "structured_mask", "lottery_ticket"])
    parser.add_argument("--scope", type=str, default="layer",
                        choices=["layer", "global"],
                        help="Magnitude threshold per layer or across the model")
    parser.add_argument("--input_shape", type=str, default="3,32,32")
    parser.add_argument("--finetune_epochs", type=int, default=0,
                        help="Epochs of sparsity-aware fine-tuning (0 = skip)")
    parser.add_argument("--data_dir", type=str, default="data/cifar10")
    parser.add_argument("--test_inference", action="store_true",
                        help="Run an inference smoke test after pruning")
    parser.add_argument("--pruned_path", type=str, default="./pruned_model.pth")
    return parser


def _cifar10_loaders(data_dir: str):
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import (Compose, RandomCrop,
                                        RandomHorizontalFlip, ToTensor)

    transforms = {
        "train": Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(),
                          ToTensor()]),
        "test": ToTensor(),
    }
    loaders = {}
    for split in ("train", "test"):
        dataset = CIFAR10(root=data_dir, train=(split == "train"),
                          download=False, transform=transforms[split])
        loaders[split] = DataLoader(dataset, batch_size=256,
                                    shuffle=(split == "train"), num_workers=2)
    return loaders


def main(args) -> None:
    logger = setup_logging("tinyp", "logs")
    logger.info("TinyP session started")

    try:
        logger.info(f"Loading model from {args.model_path}")
        model, _aux = load_model(args.model_path, arch=args.arch)
        dummy_input = torch.randn(1, *[int(d) for d in args.input_shape.split(",")])

        print("\n" + "=" * 60)
        print("ORIGINAL MODEL ARCHITECTURE")
        print("=" * 60)
        print(model)
        print(f"\nSize: {get_model_size(model) / MiB:.2f} MiB | "
              f"Sparsity: {get_model_sparsity(model) * 100:.2f}%")

        pruner = Pruner(model, logger=logger)
        pruned = pruner.prune(sparsity=args.sparsity, method=args.method,
                              scope=args.scope, example_input=dummy_input)

        print("\n" + "=" * 60)
        print(f"PRUNED MODEL ARCHITECTURE ({args.method} @ {args.sparsity})")
        print("=" * 60)
        print(pruned)
        print(f"\nSize (dense):   {get_model_size(pruned) / MiB:.2f} MiB")
        print(f"Size (nonzero): "
              f"{get_model_size(pruned, count_nonzero_only=True) / MiB:.2f} MiB")
        print(f"Sparsity:       {get_model_sparsity(pruned) * 100:.2f}%")

        rows = pruner.summary()
        if rows:
            print(f"\n{'Layer':<28}{'Shape':<24}{'Sparsity':>9}")
            print("-" * 61)
            for row in rows:
                print(f"{row['name']:<28}{str(row['shape']):<24}"
                      f"{row['sparsity'] * 100:>8.2f}%")

        if args.finetune_epochs > 0:
            from train import evaluate, finetune

            logger.info(f"Fine-tuning for {args.finetune_epochs} epochs")
            loaders = _cifar10_loaders(args.data_dir)
            before = evaluate(pruned, loaders["test"], verbose=False)
            print(f"\nAccuracy before fine-tuning: {before:.2f}%")
            pruned, best = finetune(
                pruned, loaders["train"], epochs=args.finetune_epochs,
                pruner=pruner if args.method != "structured_conv" else None,
                test_loader=loaders["test"])
            print(f"Best accuracy after fine-tuning: {best:.2f}%")

        if args.test_inference:
            logger.info("Running inference test")
            pruner.detach()
            predictions = get_classification(pruned, dummy_input, topk=3)
            print(f"\nTest output (top-3 class indices): {predictions}")

        logger.info(f"Saving pruned model to {args.pruned_path}")
        pruner.export(args.pruned_path, pruned)
        print(f"\nModel saved to {args.pruned_path}")
        logger.info("TinyP session completed successfully")

    except Exception as exc:
        logger.error(f"Error during pruning: {exc}")
        raise


if __name__ == "__main__":
    main(build_parser().parse_args())
