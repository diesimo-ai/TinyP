# TinyP — Design Spec

**Date:** 2026-08-02
**Status:** Approved, pending implementation
**Author:** Afonso Diela

---

## 1. What TinyP is

A lightweight **post-training pruning** module for PyTorch models, built as the pruning member of
the `Tiny<X>` series (`TinyQ` quantization, `TinyP` pruning, `TinyC` compiler, `TinyI` interpreter).

TinyP is the "Pass 2: Surgical" artifact for MIT 6.5940 Lab 1 — it takes the lab's notebook code and
turns it into a reusable library that runs on models the lab never saw.

**Design anchors:**

- **Offline-first.** No module in the import path ever hits the network. Asset download is a separate,
  explicit command.
- **Edge-friendly.** Pruning must not add inference overhead. Whatever the model costs after pruning
  is what it costs — no per-forward mask multiplies.
- **Honest metrics.** If a method does not make the model faster, the benchmark says so.
- **Composable with TinyQ.** Prune → quantize is the Deep Compression pipeline; TinyP's output must be
  an ordinary `nn.Module` that `Quantizer.quantize()` accepts unchanged.

## 2. Source material

MIT 6.5940 Lab 1 (`resources/Lab1_last.ipynb`, 110 cells). The lab contributes:

| Lab artifact | Cell | Fate in TinyP |
|---|---|---|
| `fine_grained_prune(tensor, sparsity)` | 40 | ported verbatim into `tinyp.py` |
| `FineGrainedPruner` | 47 | absorbed into `Pruner`, mask dict retained |
| `sensitivity_scan` | 52 | becomes `Pruner.sensitivity_scan()` |
| `channel_prune` | 79 | **generalized** — see §5 |
| `get_input_channel_importance` / `apply_channel_sorting` | 86 | generalized alongside `channel_prune` |
| metrics (`get_sparsity`, `get_model_size`, …) | 16 | ported to `utils.py` |
| `measure_latency` | 94 | ported to `utils.py` |
| `train` / `evaluate` | 13, 14 | ported to `train.py`, device-agnostic |
| VGG arch | 12 | `models/vgg.py`, reference arch only |
| golden test vectors | 18, 81 | become pytest cases (§8) |

## 3. Repo layout

Flat root, mirroring TinyQ file-for-file so the two repos read side by side.

```
TinyP/
├── tinyp.py                 # Pruner facade + both pruning algorithms
├── train.py                 # finetune(), train(), evaluate() — sparsity-aware
├── utils.py                 # model loading, metrics, inference helpers
├── examples.py              # CLI entry point
├── bench.py                 # original vs pruned comparison
├── models/
│   ├── __init__.py          # arch registry
│   ├── vgg.py               # lab VGG for CIFAR-10
│   └── .gitkeep             # downloaded weights land here (gitignored)
├── scripts/
│   └── fetch_assets.py      # explicit one-time download
├── tests/                   # pytest
├── docs/specs/              # this document
├── data/  logs/             # gitignored
├── pyproject.toml           # uv-managed
├── requirements.txt         # mirror, for pip users
├── README.md  LICENSE  .gitignore
```

## 4. Core API

```python
from tinyp import Pruner

pruner = Pruner(model, logger=None)

model = pruner.prune(
    sparsity=0.9,
    method="magnitude",                 # magnitude | structured_conv | structured_mask | lottery_ticket
    layer_types=("Conv2d", "Linear"),
    scope="layer",                      # "layer" (lab default) | "global"
    sparsity_dict=None,                 # per-layer override; wins over `sparsity`
    exclude=("classifier",),            # module-name substrings to skip
    example_input=None,                 # required for structured_conv
)

pruner.masks                 # {param_name: bool tensor}; unstructured methods only
pruner.summary()             # per-layer sparsity table — the before/after demo
pruner.apply(model)          # re-assert masks once
pruner.attach(model)         # register hooks: auto re-assert after each optimizer step
pruner.detach()
pruner.sensitivity_scan(model, eval_fn, scan_start=0.4, scan_end=1.0, step=0.1)
pruner.export(path, model)
```

`Pruner(model)` takes the model at construction — a deliberate divergence from TinyQ's
`Quantizer(logger)` + `quantize(model, ...)`, because pruning is stateful: masks belong to a
specific model instance, whereas quantization is a pure transform.

## 5. Pruning methods

| method | mechanism | shape change | speedup | applies to |
|---|---|---|---|---|
| `magnitude` | zero lowest-\|W\| weights, retain mask | no | none | any model |
| `structured_conv` | rank input channels by Frobenius norm, sort, **physically resize** conv/BN/next-conv | **yes** | **real** | plain conv chains |
| `structured_mask` | zero whole channels, no resize | no | none | any model |
| `lottery_ticket` | stub — raises `NotImplementedError`, IMP recipe in docstring | — | — | — |

### 5.1 `magnitude` (unstructured)

The lab's `fine_grained_prune` generalized with a `scope` parameter:

- `scope="layer"` — per-tensor `kthvalue` threshold. Reproduces the notebook exactly.
- `scope="global"` — one threshold across all selected weights concatenated. Not in the lab; required
  by the TinyP spec ("global/unstructured on weights"). Naturally allocates more sparsity to layers
  with small-magnitude weights.

`sparsity_dict` supports the lab's Question-5 per-layer assignment, and is what
`sensitivity_scan` produces.

Weights are zeroed **in place**; the `Pruner` keeps `masks` so fine-tuning can re-assert them.
No wrapper modules, no forward hooks at inference — a pruned model has exactly the same forward
cost as before, which is the honest outcome for unstructured sparsity on dense hardware.

### 5.2 `structured_conv` — the part that isn't in the lab

The notebook hardcodes `model.backbone` as a flat `nn.Sequential` and zips
`all_convs[i]` with `all_bns[i]`. That works for VGG and silently corrupts anything else.
TinyP replaces it with `_resolve_conv_chain(model, example_input)`:

1. **Execution-order trace.** Forward hooks record true dataflow order of every
   `Conv2d`/`BatchNorm2d`/`Linear`. `named_modules()` gives *definition* order, which does not
   match dataflow on non-trivial models.
2. **Reject module reuse.** Any module invoked more than once implies weight sharing or a loop → refuse.
3. **Adjacency validation.** For each consecutive conv pair: `prev.out_channels == next.in_channels`,
   both `groups == 1` (rejects depthwise), and each BN's `num_features` matches its conv.
4. **Branch detection.** Attempt `torch.fx.symbolic_trace` (part of torch — no new dependency). If it
   succeeds, refuse when a conv output feeds an `add`/`cat` or has more than one consumer — that is
   the ResNet residual case. If tracing fails, fall back to steps 1–3 and emit a warning that
   verification was partial.
5. **Never prune the final conv's output**, which would require resizing the classifier. The lab makes
   the same choice (it only supplies `n_conv - 1` ratios).

Failure raises `UnsupportedTopologyError` naming the offending layer and pointing at
`structured_mask` as the fallback.

**Improvement over the lab:** after `weight.set_()`, TinyP also updates `conv.out_channels`,
`conv.in_channels` and `bn.num_features`, so `print(model)` reflects the new shapes. The notebook
explicitly warns that it does not ("Tensor's shape has been changed, but the print info of model
doesn't change"). This fix is what makes the README's before/after demo meaningful.

### 5.3 `structured_mask`

Channel-granular zeroing with no resize. Runs on any architecture including HF transformers, since
it needs no graph analysis. Provides no speedup and makes no such claim — it exists as an analysis
tool and as the honest fallback when `structured_conv` refuses.

## 6. Fine-tuning

Pruned weights are resurrected by gradient updates unless masks are re-asserted after every
optimizer step. TinyP handles this in two layers:

- **`tinyp.py`** owns `Pruner.attach(model)`, which registers hooks that re-assert masks. This works
  with any training loop the user writes.
- **`train.py`** owns an opt-in `finetune(model, dataloader, epochs, lr, pruner=...)` that wraps the
  lab's loop (SGD + `CosineAnnealingLR` + `CrossEntropyLoss`) and tracks the best sparse checkpoint.

The core module stays as focused as `tinyq.py`; the training dependency is opt-in.

## 7. Metrics and benchmarking

`utils.py` carries the lab's metrics verbatim: `get_sparsity`, `get_model_sparsity`,
`get_num_parameters(count_nonzero_only=)`, `get_model_size(data_width, count_nonzero_only)`,
`measure_latency(model, dummy_input, n_warmup, n_test)`.

MACs use `torchprofile.profile_macs` when available, otherwise a built-in forward-hook MAC counter
(pure PyTorch, ~40 lines). No hard dependency either way.

`bench.py` reports **two size metrics**, because the masks-vs-removal split demands it:

```
                   Original        Pruned          Ratio
Sparsity           0.00%           90.00%          -
Params             9.23 M          9.23 M          1.0x
Size (dense)       35.20 MiB       35.20 MiB       1.0x
Size (nonzero)     35.20 MiB       3.52 MiB        10.0x
MACs               606 M           606 M           1.0x
Latency (CPU)      41.2 ms         41.1 ms         1.0x
Accuracy           92.95%          -               -
```

Reporting unchanged latency for unstructured pruning is the correct result and directly illustrates
the lecture's point about sparse-hardware support. Latency is measured on CPU by default (edge
simulation, as the lab does), with `--device` to override.

## 8. Testing

`pytest`, with two golden checks lifted from the lab that guard the refactor:

| test | guards |
|---|---|
| `test_fine_grained_prune_matches_lab_mask` | exact 5×5 mask from notebook cell 18 |
| `test_channel_prune_macs_equals_lab` | `pruned_macs == 305_388_064` at ratio 0.3 |
| `test_channel_sorting_is_accuracy_preserving` | sorting is an equivalent transform |
| `test_resolver_rejects_resnet_residual` | branch detection fires |
| `test_resolver_rejects_depthwise` | `groups != 1` detection fires |
| `test_masks_survive_optimizer_step` | `attach()` hooks actually hold |
| `test_global_vs_layer_scope` | global scope hits target sparsity overall |

If the generalization drifts from the notebook, the first two fail.

## 9. Assets and offline-first

`scripts/fetch_assets.py --vgg --cifar10` downloads, once and explicitly:

- `https://hanlab18.mit.edu/files/course/labs/vgg.cifar.pretrained.pth` → `models/vgg-cifar10/`
- CIFAR-10 via `torchvision.datasets.CIFAR10(download=True)` → `data/cifar10/`

Nothing in `tinyp.py`, `bench.py` or `examples.py` touches the network.

## 10. CLI

```bash
python examples.py \
    --model_path ./models/vgg-cifar10 \
    --arch vgg \
    --sparsity 0.9 \
    --method magnitude \
    --test_inference \
    --finetune_epochs 5 \
    --pruned_path ./pruned_model

python bench.py --model_path ./models/vgg-cifar10 --arch vgg \
    --sparsity 0.9 --method magnitude --device cpu
```

## 11. Deliberate scope decisions

- **`datasets` (HF)** moved to an optional `[hf]` extra. `torchvision.datasets.CIFAR10` covers the
  current need; HF `datasets` pulls pyarrow/pandas for no present use.
- **MACs, not `torch.profiler` FLOPs.** MACs are what the lab measures and what makes the
  `305388064` golden test possible. `torch.profiler` op-level breakdown is a roadmap item.
- **Foundation models** are roadmap. `magnitude` and `structured_mask` will already run on them;
  only `structured_conv` will not.
- **Structured pruning does not attempt general graph handling** in v0.1. A `torch.fx`
  dependency-graph resolver (ResNet/MobileNet support) is the headline roadmap item.

## 12. Roadmap

**v0.1 scope (this spec):**

- Magnitude pruning (layer + global scope)
- Structured channel pruning with real tensor removal
- Sensitivity scan
- Sparsity-aware fine-tuning

**Future (README roadmap section):**

- [ ] `lottery_ticket` — iterative magnitude pruning
- [ ] `torch.fx` dependency graph → ResNet / MobileNet structured support
- [ ] Gradient-based importance (the W8A8 equivalent: first-order / Taylor criteria)
- [ ] N:M semi-structured sparsity (2:4 for Ampere sparse tensor cores)
- [ ] Foundation-model support (see `awesome-smol`)
- [ ] TinyP → TinyQ chaining: full Deep Compression pipeline

## 13. Conventions

- Commits are authored by the repository author. **No `Co-Authored-By` trailers, no generated-by
  attribution.**
- Environment managed with `uv`; `requirements.txt` shipped as a mirror for pip users.
- PEP 8, type hints on public functions, docstrings citing the lab cell where code originated.
