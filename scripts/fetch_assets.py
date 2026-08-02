"""One-time asset download for TinyP.

This is the only module in the repository that performs network I/O. Nothing
reachable from ``import tinyp`` touches the network.

Usage:
    python scripts/fetch_assets.py --all
    python scripts/fetch_assets.py --vgg
"""
import argparse
import os
import sys
from urllib.request import urlretrieve

VGG_CIFAR10_URL = "https://hanlab18.mit.edu/files/course/labs/vgg.cifar.pretrained.pth"
VGG_DIR = "models/vgg-cifar10"
CIFAR10_DIR = "data/cifar10"


def download_url(url: str, model_dir: str = ".", overwrite: bool = False) -> str:
    """Download ``url`` into ``model_dir``. Adapted from MIT 6.5940 Lab 1, cell 11.

    The lab sets ``ssl._create_default_https_context = _create_unverified_context``
    to work around Colab. That globally disables TLS verification for the whole
    process and exposes every subsequent HTTPS call to interception, so it is
    deliberately not carried over — the host serves a valid certificate.
    """
    os.makedirs(model_dir, exist_ok=True)
    target = os.path.join(os.path.expanduser(model_dir), url.split("/")[-1])

    if os.path.exists(target) and not overwrite:
        print(f"Already present: {target}")
        return target

    sys.stderr.write(f'Downloading "{url}" to {target}\n')
    urlretrieve(url, target)
    return target


def fetch_vgg(overwrite: bool = False) -> str:
    """MIT 6.5940 pretrained VGG-CIFAR10 checkpoint (~35 MB)."""
    path = download_url(VGG_CIFAR10_URL, VGG_DIR, overwrite)
    print(f"VGG-CIFAR10 checkpoint: {path}")
    return path


def fetch_cifar10() -> str:
    """CIFAR-10 train and test splits (~170 MB)."""
    from torchvision.datasets import CIFAR10

    for train in (True, False):
        CIFAR10(root=CIFAR10_DIR, train=train, download=True)
    print(f"CIFAR-10: {CIFAR10_DIR}")
    return CIFAR10_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TinyP assets")
    parser.add_argument("--vgg", action="store_true",
                        help="MIT 6.5940 pretrained VGG-CIFAR10 checkpoint")
    parser.add_argument("--cifar10", action="store_true", help="CIFAR-10 dataset")
    parser.add_argument("--all", action="store_true", help="everything")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-download even if the file exists")
    args = parser.parse_args()

    if not (args.vgg or args.cifar10 or args.all):
        parser.error("choose at least one of --vgg, --cifar10, --all")
    if args.vgg or args.all:
        fetch_vgg(args.overwrite)
    if args.cifar10 or args.all:
        fetch_cifar10()


if __name__ == "__main__":
    main()
