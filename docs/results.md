# TinyP Benchmark Results — VGG-CIFAR10

A worked instance of the protocol in [`BENCHMARK.md`](../BENCHMARK.md): one model, one
machine, every step followed and every number reported. Use it as the template for your own
runs — the hardware and checkpoint below are incidental, the shape of the report is not.

Model is VGG-CIFAR10, the same pretrained network used in MIT 6.5940 Lab 1, which makes the
dense baseline independently checkable against the lab's published figure.

## Setup

| | |
|---|---|
| Model | VGG (8 conv + 1 fc), 9,228,362 parameters |
| Checkpoint | `vgg.cifar.pretrained.pth` (MIT 6.5940 Lab 1) |
| Dataset | CIFAR-10 test split, 10,000 images |
| CPU | 12th Gen Intel Core i5-12450HX (8 torch threads) |
| GPU | NVIDIA GeForce RTX 4050 Laptop (6 GB) |
| Software | torch 2.13.0+cu130, torchvision 0.28.0+cu130, torchprofile 0.1.0, Python 3.12.3 |
| Measured | 2026-08-02, TinyP v0.1.0 |

Protocol as specified in `BENCHMARK.md`, with these run-specific choices: latency on **CPU**
at batch size 1 with a 3×32×32 input, 20 warmup then 100 timed iterations; accuracy on GPU
over the full test split; MACs from `torchprofile`; fine-tuning 5 epochs of SGD (lr 0.01,
momentum 0.9, weight decay 1e-4, cosine annealing) with masks re-asserted after every
optimizer step.

**Noise floor:** dense CPU latency varied between 5.86 ms and 6.25 ms across runs (~6%).
Any speedup below ~1.1× is reported below as noise.

## Dense baseline

| Metric | Value |
|---|---|
| Accuracy | **92.95%** |
| Parameters | 9.23 M |
| Size | 35.20 MiB |
| MACs | 606 M |
| CPU latency | 5.86 – 6.25 ms |

The accuracy matches the figure reported in the lab, confirming the checkpoint and
architecture are faithful. Reproducing a known baseline before measuring anything else is
worth the two minutes — it catches a wrong checkpoint or a drifted architecture immediately.

## `magnitude` — fine-grained, 90% sparsity, layer scope

| Metric | Original | Pruned | Ratio |
|---|---|---|---|
| Sparsity | 0.00% | 89.95% | — |
| Params | 9.23 M | 9.23 M | 1.00× |
| Size (dense) | 35.20 MiB | 35.20 MiB | 1.00× |
| Size (nonzero) | 35.20 MiB | 3.54 MiB | 9.95× |
| MACs | 606 M | 606 M | 1.00× |
| CPU latency | 5.86 ms | 5.50 ms | 1.06× (noise) |
| Accuracy | 92.95% | 14.57% | — |
| **Accuracy after 5-epoch fine-tune** | 92.95% | **91.93%** | −1.02 pts |

Ten-fold reduction in nonzero weights, **zero** reduction in computation or latency. That is
the expected result, not a shortcoming: fine-grained sparsity is irregular, so a dense GEMM
kernel does exactly the same work whether or not the operands are zero. The 1.06× latency
figure sits inside the 6% noise floor and is not a speedup.

Uniform 90% sparsity costs 78 accuracy points up front, and fine-tuning recovers nearly all
of it. Per-layer rates chosen from `sensitivity_scan()` would do better than a uniform ratio.

## `structured_conv` — channel pruning, 30% ratio

| Metric | Original | Pruned | Ratio |
|---|---|---|---|
| Sparsity | 0.00% | 0.00% | — |
| Params | 9.23 M | 5.01 M | 1.84× |
| Size (dense) | 35.20 MiB | 19.13 MiB | 1.84× |
| Size (nonzero) | 35.20 MiB | 19.13 MiB | 1.84× |
| MACs | 606 M | 305 M | **1.98×** |
| CPU latency | 6.25 ms | 3.84 ms | **1.63×** |
| Accuracy | 92.95% | 36.80% | — |
| **Accuracy after 5-epoch fine-tune** | 92.95% | **92.35%** | −0.60 pts |

Sparsity reads 0% because nothing was zeroed — the tensors are physically smaller. Every
other metric is a genuine reduction, requiring no special runtime.

Two results worth naming, both of which the lab asks about directly:

- **A 30% channel cut gives a 1.98× MAC reduction**, not 1.43×, because removing channels
  shrinks each convolution's input *and* output dimension at once: `(1 − 0.3)² ≈ 0.49`.
- **Latency improves 1.63×, less than the 1.98× MAC reduction.** Compute is not the only
  cost; memory traffic and per-layer overhead do not shrink quadratically.

## Storage: reported vs. achievable

`bench.py`'s "Size (nonzero)" is a *theoretical* figure — the size the weights would occupy
if every zero were free. It is not what lands on disk. Measured, for the 90%
magnitude-pruned model:

| Format | Size | Ratio |
|---|---|---|
| Dense `state_dict` (`torch.save`) | 35.24 MB | 1.00× |
| COO sparse (`.to_sparse()`) | 31.66 MB | 1.11× |
| CSR sparse (2D reshape, int64 indices) | 17.67 MB | 1.99× |
| Bitmask + packed nonzero values | 4.68 MB | **7.53×** |
| *Theoretical (nonzero count only)* | *3.54 MiB* | *9.95×* |

Every sparse format spends real bytes recording **where** the nonzeros are, and that
overhead dominates at float32 precision:

- **COO** stores one int64 index *per dimension* per nonzero, so a 4D conv weight pays
  32 bytes of index for every 4 bytes of value. It recovers essentially nothing.
- **CSR** — the format named in the lecture notes — stores one int64 column index per
  nonzero plus a row-pointer array. That is still 8 bytes of index per 4 bytes of value,
  landing at 2×, not 10×.
- **A bitmask** costs 1 bit per element regardless of density, which is why it reaches
  7.53× and gets closest to the ceiling.

So the commonly quoted "90% sparsity → 10× smaller model" is an **upper bound assuming index
overhead is free**, not a delivered figure. Narrowing that gap is exactly why Deep
Compression follows pruning with quantization (fewer bits per value, so indices hurt less in
relative terms) and then entropy coding.

Structured pruning sidesteps the issue entirely: its 19.16 MB checkpoint is an ordinary
dense tensor file, 1.84× smaller with no special format, decoder or hardware support.

## Choosing between them

| If you need | Use | Because |
|---|---|---|
| Maximum compression, custom runtime available | `magnitude` | 7.5–10× on weights, ~1 pt accuracy cost |
| Lower latency on stock hardware | `structured_conv` | Real 1.63× speedup, no runtime changes |
| To prune a ResNet or a transformer | `magnitude` | `structured_conv` refuses branching topologies |

## Reproducing

```bash
python scripts/fetch_assets.py --all

python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method magnitude --sparsity 0.9 --device cpu --eval

python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --device cpu --eval

python examples.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method magnitude --sparsity 0.9 --finetune_epochs 5 \
    --pruned_path models/pruned-vgg-magnitude-0.9.pth

python examples.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --finetune_epochs 5 \
    --pruned_path models/pruned-vgg-structured-0.3.pth
```

Numbers will differ on other hardware. The protocol in [`BENCHMARK.md`](../BENCHMARK.md)
does not.
