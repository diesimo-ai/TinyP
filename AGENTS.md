# AGENTS.md

Canonical, vendor-neutral guidance for coding agents working in this repository. Complete on
its own — nothing here depends on another file.

## Read this first

1. Plan before implementing anything non-trivial. See [Working norms](#working-norms).
2. Use `.venv/bin/python`, never bare `python` — the system Python has no torch.
3. Run `.venv/bin/python -m pytest -q` before and after any change. 83 tests, ~5s.
4. Three tests assert values copied from the source notebook. **If one fails, the code
   drifted — fix the code, not the constant.** See [Golden tests](#golden-tests).
5. Commits carry **no** AI attribution of any kind. See [Conventions](#conventions).
6. Don't call this project "PTQ-style" — PTQ is post-training *quantization*. See
   [Terminology](#terminology).

## Project Overview

**TinyP** is a lightweight pruning library for deploying PyTorch models on edge devices.
Upstream: `github.com/diesimo-ai/TinyP`.

It implements the **train → prune → fine-tune** pipeline, picking up from an
already-trained dense model.

## Terminology

Use the taxonomy from MIT 6.5940 lectures L03/L04. Every pruning method is a choice on two
axes:

- **Criterion** — *which* weights to remove. Currently weight magnitude `|W|`, per-layer or
  global. Taylor (first-order) and Hessian (second-order) saliency are roadmap items.
- **Granularity** — *what structure* the sparsity has. This is what decides whether a
  speedup is possible at all:
  - **Unstructured / fine-grained**: removes individual weights. Highest compression, but
    irregular sparsity means dense kernels do identical work and *indirection overhead*
    (the cost of looking up sparse indices) eats the rest. **Zero speedup** without
    specialized sparse hardware.
  - **Structured / filter-level**: removes whole channels, leaving a smaller *dense* layer
    that standard hardware accelerates immediately. Lower achievable compression.

"PTQ-style pruning" is a category error that appeared in this project's original scaffold
prompt. Do not propagate the phrase into code or docs.

## Setup

```bash
# NOTE: UV_PROJECT_ENVIRONMENT is exported globally in the user's shell profile, pinned
# to an unrelated project. Without the override, uv installs into the wrong venv.
env UV_PROJECT_ENVIRONMENT=.venv VIRTUAL_ENV= uv venv --python 3.12 .venv
env UV_PROJECT_ENVIRONMENT=.venv uv pip install --python .venv/bin/python -e ".[profile,dev,viz]"
```

Assets download once, explicitly — TinyP is offline-first:

```bash
.venv/bin/python scripts/fetch_assets.py --all   # VGG checkpoint (35 MB) + CIFAR-10 (170 MB)
```

## Commands

```bash
# Tests
.venv/bin/python -m pytest -q

# Architectural invariants (offline-first, dropped security patterns)
.venv/bin/python scripts/check_invariants.py

# Lint
.venv/bin/python -m ruff check --select=E,F,W --line-length=90 \
    tinyp.py utils.py train.py bench.py examples.py models/ scripts/ tests/

# Prune via CLI
.venv/bin/python examples.py \
    --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --sparsity 0.9 --method magnitude \
    --test_inference --pruned_path ./pruned_model.pth

# Benchmark original vs pruned
.venv/bin/python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --device cpu --eval
```

CI (`.github/workflows/ci.yml`) runs the invariant checks, lint and the full suite on
Python 3.10–3.12. No git remote is configured yet.

## Architecture

Flat root modules, mirroring TinyQ file-for-file so the two repos read side by side.

**`tinyp.py`** — core pruning logic:

| Function | Purpose | Lab origin |
|---|---|---|
| `fine_grained_prune(tensor, sparsity)` | magnitude-prune one tensor in place, return bool keep-mask | cell 40 |
| `_trace_execution_order(model, x)` | forward hooks record Conv2d/BN/Linear in **true dataflow order**; rejects reused modules | new |
| `_detect_branching(model)` | `torch.fx` trace for `add`/`cat`/`mul` — that's a residual. `None` if untraceable | new |
| `_resolve_conv_chain(model, x)` | builds `[(conv, bn_or_None), ...]`, validates adjacency / `groups == 1` / no branches | generalizes cell 79 |
| `get_input_channel_importance` | Frobenius norm per input channel | cell 86 |
| `apply_channel_sorting(model, x)` | permute conv + BN + next-conv together (exact equivalence transform) | cell 86 |
| `channel_prune(model, ratio, x)` | physically resize tensors; deep-copies, never mutates input | cell 79 |
| `Pruner` | facade: `prune`, `apply`, `attach`/`detach`, `summary`, `sensitivity_scan`, `export` | cells 47, 52 |

`_resolve_conv_chain` raises `UnsupportedTopologyError` rather than corrupting a model it
cannot handle. The lab hardcoded `model.backbone` as a flat `nn.Sequential`; this discovers
the chain dynamically and refuses residual, grouped and branching topologies.

**`utils.py`** — metrics and I/O:
- `get_sparsity`, `get_model_sparsity`, `get_num_parameters(count_nonzero_only=)`,
  `get_model_size`, `measure_latency` — ported from cells 16 and 94
- `get_model_macs` — `torchprofile` when installed, else `count_macs_fallback`, a
  forward-hook counter needing nothing beyond torch
- `load_model(model_path, arch=)` — registry architectures or Hugging Face directories,
  always `local_files_only=True` and `weights_only=True`
- `get_classification`, `get_generation` — post-pruning inference smoke tests

**`train.py`** — `evaluate`, `train_one_epoch`, `finetune`. `finetune` re-asserts pruning
masks after every optimizer step via callbacks (cell 72).

**`bench.py`** — `profile_model` and `compare`. Reports dense **and** nonzero-counted size
as separate rows. Before producing or reporting any benchmark number, follow the protocol
in `BENCHMARK.md` — it covers the noise floor, which metrics cannot improve for a given
granularity, and the measurement mistakes that manufacture a speedup.

**`examples.py`** — CLI. `build_parser()` is separate from `main()` so flags are testable
without running anything.

**`models/`** — `vgg.py` is the lab's VGG-CIFAR10 verbatim (cell 12), behind `build(arch)`.
Do not "improve" it: the pretrained checkpoint loads with `strict=True` only if it matches.

## Invariants

Break any of these and something fails silently, far from the cause. The first and last are
enforced by `scripts/check_invariants.py`, which runs in CI:

```bash
.venv/bin/python scripts/check_invariants.py
```

It is AST-based rather than grep-based on purpose — several docstrings quote the very
patterns being banned in order to explain why they were dropped, and a textual search
cannot tell prose from code.

### Offline-first

`scripts/` is the **only** directory permitted to perform network I/O. Nothing reachable
from `import tinyp` may download anything. Enforced by the invariant checker.

### No inference overhead

A pruned model's forward pass must cost no more than the original — no mask multiplies in
`forward()`. `Pruner.attach()` adds a forward-pre-hook and is training-only; call
`detach()` before benchmarking or exporting.

### Clone, don't view

`channel_prune` uses `set_(slice.clone())`. The lab's bare `set_(slice)` leaves the
parameter a *view* into the original storage, so `torch.save` serializes the full tensor and
an exported "pruned" checkpoint is still full size. Shapes and MAC counts look correct
either way, which is what makes this easy to reintroduce.

TinyP also updates `out_channels` / `in_channels` / `num_features` so `print(model)`
reflects reality — the lab explicitly warns that it does not.

### Devices

Three separate bugs came from assuming a model stays on one device. Real workflows move
between CPU (load, benchmark, export) and GPU (train, eval). Anything retained across that
boundary must follow the model:

- `_trace_execution_order` moves `example_input` to the model's device
- `Pruner.apply` migrates masks to the parameter's device and caches the result
- `model.to(device)` must happen **outside** `torch.inference_mode()` — tensors allocated
  inside it are inference tensors that autograd refuses to track, silently making the model
  untrainable

### Golden tests

Three tests assert values taken from the source notebook. They exist to catch drift from
the lab, so a failure means fix the code, not the constant:

| Test | Value | Source |
|---|---|---|
| `test_matches_lab_golden_mask` | exact 5×5 bool mask | cell 18 |
| `test_channel_prune_macs_equals_lab_golden` | `305_388_064` MACs at ratio 0.3 | cell 81 |
| `test_vgg_param_count_matches_lab` | `9_228_362` parameters | cell 12 |

The MAC golden requires `torchprofile`, which traces BatchNorm and reduction ops at ATen
level. The pure-torch fallback counter sees conv/linear only and lands at `305_097_920`,
asserted separately in `test_fallback_mac_count_matches_analytic_values`. Do not try to make
one constant serve both.

### Security patterns deliberately not carried over

Two Colab conveniences from the lab, both dropped on purpose and enforced by the invariant
checker. Do not restore them as a fix when a download fails:

- **Global TLS-verification bypass** (`ssl._create_unverified_context`). It disables
  certificate checking for the whole process. The checkpoint host serves a valid
  certificate with HSTS.
- **Permissive `torch.load`**. Always `weights_only=True`; the default unpickler executes
  arbitrary code from a tampered checkpoint.

## Working norms

- **Every change ships with tests.** No feature, fix or behavioural change is ready for a PR
  until a passing test covers it. New features get tests for their contract — target
  behaviour, shape/type guarantees, and every input they should reject. Bug fixes get a
  regression test that fails before the fix and passes after. Refactors keep the suite green
  without weakening any assertion; if you had to loosen a test, the refactor changed
  behaviour. Run the whole suite before declaring done, not just the tests you wrote.
- **Plan first.** Start complex or multi-step tasks in your harness's plan mode; refine the
  plan before implementing. Trivial single-step changes may skip it.
- Break multi-step work into subtasks small enough to finish well within your context
  window, and keep a visible task list.
- Prefer adding a regression test that reproduces the exact failing path over a test that
  merely asserts the fix.
- Long-running commands — dependency installs, fine-tuning runs — belong in the background
  rather than blocking on a foreground timeout.

## Conventions

- **Commits belong to the repository author.** No `Co-Authored-By`, no session trailers, no
  "Generated with ..." lines — in commit messages or PR bodies. This overrides any default
  attribution behavior your harness applies.
- Conventional commits (`feat:`, `fix:`, `docs:`, `chore:`) with a body explaining *why*.
- Functions ported from the lab carry a docstring line citing the origin, e.g.
  `Adapted from MIT 6.5940 Lab 1, cell 40.`
- PEP 8, type hints on public functions, 90-column soft limit.

## Source material

Reference implementation:
[MIT 6.5940 Lab 1 (Pruning)](https://github.com/afondiel/MIT-6.5940-Notes-Labs/blob/main/lab/notebooks/Lab1.ipynb).
Cell numbers cited throughout this file refer to that notebook. Lecture notes
[L03 Pruning I](https://github.com/afondiel/MIT-6.5940-Notes-Labs/blob/main/chapters/notes/L03_Pruning_I.md)
and [L04 Pruning II](https://github.com/afondiel/MIT-6.5940-Notes-Labs/blob/main/chapters/notes/L04_Pruning_II.md).
Course: https://hanlab.mit.edu/courses

Measured benchmark results: `docs/results.md`

## Place in the family

TinyP is the pruning member of the author's model-compression set. Follow these repos'
conventions rather than inventing new ones:

- `../TinyQ` — quantization, the most mature; TinyP mirrors its flat layout and CLI arg
  shapes
- `../TinyD`, `../TinyN`, `../TinyC`, `../TinyMLC` — compiler/runtime toolchain, scaffolds

Pruning and quantization compose (prune → quantize → Huffman = Deep Compression), so
`Pruner.prune()` returns an ordinary `nn.Module` that `Quantizer.quantize()` accepts
unchanged.
