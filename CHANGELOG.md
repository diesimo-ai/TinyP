# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Nothing yet. See the [Roadmap](ROADMAP.md) for what is planned.

## [0.1.0] - 2026-08-03

Initial release. TinyP refactors [MIT 6.5940](https://hanlab.mit.edu/courses) Lab 1
(Pruning) into a reusable library that runs on models the lab never saw.

### Added

#### Pruning — `tinyp.py`

- `Pruner` facade with `prune()`, `apply()`, `attach()` / `detach()`, `summary()`,
  `sensitivity_scan()` and `export()`.
- **`magnitude`** — fine-grained magnitude pruning. Per-layer scope reproduces the lab's
  behaviour exactly; **global scope**, which the lab does not implement, applies a single
  threshold across all selected weights. Accepts a per-layer `sparsity_dict`, an `exclude`
  list and a `layer_types` filter.
- **`structured_conv`** — filter/channel pruning with *physical* tensor removal, preceded by
  Frobenius-norm channel sorting. Generalizes the lab's `channel_prune`, which hardcoded
  `model.backbone` as a flat `nn.Sequential`:
  - conv chains are discovered from **execution order** via forward hooks, since
    `named_modules()` returns definition order, which does not match dataflow on
    non-trivial models;
  - `torch.fx` tracing detects tensor-merging ops, so residual topologies raise
    `UnsupportedTopologyError` instead of being silently corrupted;
  - grouped/depthwise convolutions, reused modules and non-adjacent layers are likewise
    refused, each with a message naming the offending layer and suggesting an alternative;
  - sliced tensors are **cloned rather than viewed**, so exported checkpoints are genuinely
    smaller on disk, and `out_channels` / `in_channels` / `num_features` are updated so
    `print(model)` reflects the new shapes. The lab explicitly notes that it does not.
- **`structured_mask`** — channel-granular zeroing without resizing. Runs on any
  architecture, including those `structured_conv` refuses, and makes no speedup claim.
- **`lottery_ticket`** — explicit stub raising `NotImplementedError` with the iterative
  magnitude pruning recipe in its docstring.
- `sensitivity_scan()` — per-layer accuracy-versus-sparsity curves for choosing per-layer
  ratios instead of a uniform one.

#### Training — `train.py`

- `finetune()` — sparsity-aware fine-tuning (SGD, cosine annealing) that re-asserts pruning
  masks after every optimizer step, so gradient updates cannot resurrect pruned weights.
- `evaluate()` and `train_one_epoch()`, both device-agnostic; the lab hardcodes `.cuda()`.

#### Metrics and benchmarking — `utils.py`, `bench.py`

- Sparsity, parameter count, model size (dense and nonzero-counted), MACs and latency.
- MAC counting via `torchprofile` when installed, falling back to a built-in forward-hook
  counter that needs nothing beyond `torch`.
- `bench.py` reports dense **and** nonzero-counted size as separate rows, because
  unstructured and structured pruning compress along different axes and one number cannot
  represent both honestly.

#### Model loading and tooling

- `load_model()` for registered architectures and Hugging Face directories, always offline.
- `models/vgg.py` — the lab's VGG-CIFAR10 (9,228,362 parameters) behind an arch registry.
- `examples.py` — CLI for prune → optional fine-tune → inference test → export.
- `scripts/fetch_assets.py` — the only module in the repository that performs network I/O.

#### Tests

- 83 tests, including three **golden values taken from the notebook itself** as refactor
  guards: the exact 5×5 fine-grained mask (cell 18), `305,388,064` MACs at 30% channel
  pruning (cell 81) and the `9,228,362` parameter count (cell 12).
- Regression tests for the CPU↔GPU boundary: mask migration, `example_input` placement, and
  models remaining trainable after evaluation.

#### Documentation

- `README.md`, `CONTRIBUTING.md`, `ROADMAP.md`, `AGENTS.md` (canonical agent instructions) and
  `CLAUDE.md`.
- `BENCHMARK.md` — hardware-agnostic protocol for running and interpreting benchmarks,
  with a results template and a pre-publication checklist.
- `docs/results.md` — that protocol applied end to end, with measured numbers.

#### Continuous integration

- GitHub Actions workflow: lint and the full suite on Python 3.10–3.12 with CPU-only torch
  wheels, plus a fast stdlib-only job for architectural invariants.
- `scripts/check_invariants.py` — AST-based enforcement of offline-first and the two
  dropped security patterns. Parsing rather than grepping matters here, because several
  docstrings quote those patterns in order to explain why they were dropped.

### Security

Two patterns from the source notebook were deliberately **not** carried over, both Colab
conveniences with real cost:

- the global TLS-verification bypass (`ssl._create_unverified_context`), which disables
  certificate checking process-wide — the checkpoint host serves a valid certificate;
- permissive `torch.load` unpickling. TinyP always passes `weights_only=True`.

### Benchmarks

VGG-CIFAR10 on an RTX 4050 / i5-12450HX. Dense baseline reproduces the lab's **92.95%**
accuracy. Full methodology in [docs/results.md](docs/results.md).

| | `magnitude` @ 0.9 | `structured_conv` @ 0.3 |
|---|---|---|
| MACs | 606 M (1.00×) | 305 M (**1.98×**) |
| CPU latency | 5.50 ms (1.06× — noise) | 3.84 ms (**1.63×**) |
| Accuracy after 5-epoch fine-tune | 91.93% (−1.02 pts) | 92.35% (−0.60 pts) |

### Known limitations

- `structured_conv` supports plain convolution chains only. ResNet, MobileNet and
  transformer architectures are refused; use `magnitude` or `structured_mask` there. A
  `torch.fx` dependency-graph resolver is the headline roadmap item.
- Unstructured pruning yields **no** speedup on dense hardware, by design. The reported
  "nonzero size" is a theoretical figure; measured on disk, CSR reaches 2.0× and a bitmask
  format 7.5×, against a 9.95× ceiling.
- Pruning is one-shot. Iterative pruning (prune a fraction, fine-tune, repeat) is not yet
  implemented.
- `lottery_ticket` is a stub.
- Magnitude is the only criterion; Taylor and Hessian saliency are roadmap items.

[Unreleased]: https://github.com/diesimo-ai/TinyP/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diesimo-ai/TinyP/releases/tag/v0.1.0
