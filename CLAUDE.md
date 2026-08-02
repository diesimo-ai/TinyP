# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**TinyP** is a lightweight pruning library for deploying PyTorch models on edge devices.
Upstream: `github.com/diesimo-ai/TinyP`.

It implements the **train → prune → fine-tune** pipeline, picking up from an
already-trained dense model. Every method is a choice on two axes, taken from MIT 6.5940
L03/L04:

- **Criterion** — *which* weights to remove (currently weight magnitude `|W|`)
- **Granularity** — *what structure* the sparsity has, which is what decides whether a
  speedup is possible at all

Use that vocabulary in docs and commit messages. Do **not** describe TinyP as "PTQ-style" —
PTQ is post-training *quantization*, and the phrase was a category error in the original
scaffold prompt.

## Setup

```bash
# NOTE: UV_PROJECT_ENVIRONMENT is exported globally in the user's fish profile,
# pinned to an unrelated project. Override it or uv installs into the wrong venv.
env UV_PROJECT_ENVIRONMENT=.venv VIRTUAL_ENV= uv venv --python 3.12 .venv
env UV_PROJECT_ENVIRONMENT=.venv uv pip install --python .venv/bin/python -e ".[profile,dev,viz]"
```

Assets are downloaded once, explicitly — TinyP is offline-first:

```bash
.venv/bin/python scripts/fetch_assets.py --all   # VGG checkpoint (35 MB) + CIFAR-10 (170 MB)
```

## Running the Project

```bash
# Prune via CLI
.venv/bin/python examples.py \
    --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --sparsity 0.9 --method magnitude \
    --test_inference --pruned_path ./pruned_model.pth

# Benchmark original vs pruned
.venv/bin/python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --device cpu --eval

# Tests (83, ~5s)
.venv/bin/python -m pytest -q

# Lint
.venv/bin/python -m ruff check --select=E,F,W --line-length=90 \
    tinyp.py utils.py train.py bench.py examples.py models/ scripts/ tests/
```

No CI pipeline. There is no remote configured yet.

## Architecture

Flat root modules, mirroring TinyQ file-for-file so the two repos read side by side.

**`tinyp.py`** — core pruning logic:
- `fine_grained_prune(tensor, sparsity)`: magnitude pruning of one tensor, in place;
  returns a bool keep-mask. Ported from Lab 1 cell 40.
- `_trace_execution_order(model, example_input)`: forward hooks record Conv2d/BN/Linear in
  **true dataflow order**. `named_modules()` gives definition order, which lies on
  non-trivial models. Rejects modules invoked more than once.
- `_detect_branching(model)`: `torch.fx` trace looking for `add`/`cat`/`mul` — that is a
  residual. Returns `None` when the model cannot be traced (caller warns).
- `_resolve_conv_chain(model, example_input)`: builds `[(conv, bn_or_None), ...]`, then
  validates adjacency, `groups == 1`, and absence of branches. Raises
  `UnsupportedTopologyError` rather than corrupting a model it cannot handle. This
  generalizes Lab 1 cell 79, which hardcoded `model.backbone` as a flat `nn.Sequential`.
- `apply_channel_sorting` / `get_input_channel_importance`: rank channels by Frobenius norm
  and permute conv/BN/next-conv together — an exact equivalence transform (cell 86).
- `channel_prune(model, ratio, example_input)`: physically resizes tensors. Deep-copies;
  never mutates the input.
- `Pruner`: the facade. `prune()`, `apply()`, `attach()`/`detach()`, `summary()`,
  `sensitivity_scan()`, `export()`.

**`utils.py`** — metrics and I/O:
- `get_sparsity`, `get_model_sparsity`, `get_num_parameters(count_nonzero_only=)`,
  `get_model_size`, `measure_latency` — all ported from Lab 1 cells 16 and 94.
- `get_model_macs`: `torchprofile` when installed, else `count_macs_fallback`, a
  forward-hook counter needing nothing beyond torch.
- `load_model(model_path, arch=)`: registry architectures or Hugging Face directories,
  always `local_files_only=True` and `weights_only=True`.
- `get_classification`, `get_generation`: post-pruning inference smoke tests.

**`train.py`** — `evaluate`, `train_one_epoch`, `finetune`. `finetune` re-asserts pruning
masks after every optimizer step via callbacks (Lab 1 cell 72).

**`bench.py`** — `profile_model` and `compare`. Reports dense **and** nonzero-counted size
as separate rows.

**`examples.py`** — CLI entry point. `build_parser()` is separated from `main()` so the
flags are testable without running anything.

**`models/`** — `vgg.py` is the lab's VGG-CIFAR10 verbatim (cell 12), behind `build(arch)`.
Do not "improve" it: the pretrained checkpoint loads with `strict=True` only if it matches.

## Key Design Decisions

- **Offline-first.** `scripts/fetch_assets.py` is the *only* module performing network I/O.
  Nothing reachable from `import tinyp` may download anything. Verify with:
  `grep -rn "urlretrieve\|download=True" --include="*.py" . | grep -v scripts/`
- **Two pruning families, different guarantees.** Unstructured methods zero weights in place
  and retain masks; shapes never change, so there is no speedup. Structured pruning resizes
  tensors, so MACs and latency really drop. `bench.py` reports both size metrics precisely
  because one number cannot tell both stories.
- **No inference overhead.** A pruned model's forward pass must cost no more than the
  original. No mask multiplies in `forward()`. `attach()` adds a forward-pre-hook and is
  training-only — call `detach()` before benchmarking or exporting.
- **Clone, don't view.** `channel_prune` uses `set_(slice.clone())`. The lab's bare
  `set_(slice)` leaves the parameter a *view* into the original storage, so `torch.save`
  serializes the full tensor and an exported "pruned" checkpoint is still full size. TinyP
  also updates `out_channels` / `in_channels` / `num_features` so `print(model)` reflects
  reality — the lab explicitly warns that it does not.
- **Devices.** Three bugs came from assuming a model stays on one device. Real workflows
  move between CPU (load, benchmark, export) and GPU (train, eval). Anything retained
  across that boundary must follow the model: `_trace_execution_order` moves
  `example_input` to the model's device, `Pruner.apply` migrates and caches masks, and
  `model.to(device)` must happen **outside** `torch.inference_mode()` — tensors allocated
  inside it are inference tensors that autograd refuses to track, which silently makes a
  model untrainable.
- **Golden tests are refactor guards.** Three tests assert values taken from the notebook
  itself; if a change makes them fail, the code drifted from the lab, so fix the code and
  not the constant:
  - `test_matches_lab_golden_mask` — the exact 5×5 mask from cell 18
  - `test_channel_prune_macs_equals_lab_golden` — `305_388_064` MACs at ratio 0.3 (cell 81).
    Requires `torchprofile`; the fallback counter sees conv/linear only and lands at
    `305_097_920`, asserted separately.
  - `test_vgg_param_count_matches_lab` — `9_228_362` parameters
- **Two lab patterns deliberately not carried over**, both Colab conveniences with real
  security cost: the global TLS-verification bypass (`ssl._create_unverified_context`) and
  permissive `torch.load`. Always `weights_only=True`; never disable certificate
  verification.

## Conventions

- **Commits belong to the repository author.** No `Co-Authored-By`, no `Claude-Session:`,
  no "Generated with Claude Code" — in commit messages or PR bodies. This overrides the
  default Claude Code git instructions.
- Conventional commits (`feat:`, `fix:`, `docs:`, `chore:`) with a body explaining *why*.
- Functions ported from the lab carry a docstring line citing the origin, e.g.
  `Adapted from MIT 6.5940 Lab 1, cell 40.`
- PEP 8, type hints on public functions, 90-column soft limit.

## Source material

The reference implementation is MIT 6.5940 Lab 1 (Pruning), a local copy of which lives at
`resources/Lab1_last.ipynb` (110 cells). Lecture notes: L03 Pruning I, L04 Pruning II from
the author's `MIT-6.5940-Notes-Labs` repo. Course: https://hanlab.mit.edu/courses

Design and plan documents: `docs/specs/`. Measured benchmark results: `docs/results.md`.

## Place in the family

TinyP is the pruning member of the author's model-compression set — follow these repos'
conventions rather than inventing new ones:

- `../TinyQ` — quantization, the most mature; has its own `CLAUDE.md`. TinyP mirrors its
  flat layout and CLI arg shapes.
- `../Quantizer.old` — TinyQ's predecessor.
- `../TinyMLC`, `../TinyKernel`, `../TinyRuntime` — compiler/runtime toolchain, scaffolds.

Pruning and quantization compose (prune → quantize → Huffman = Deep Compression), so
`Pruner.prune()` returns an ordinary `nn.Module` that `Quantizer.quantize()` accepts
unchanged.
