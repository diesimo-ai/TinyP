# Benchmarking TinyP

How to measure what pruning actually bought you, and how to read the result.

This document is the **method** — hardware-agnostic, model-agnostic, and stable.
[`docs/results.md`](docs/results.md) is one **worked instance** of it: the same protocol
applied to a specific model on a specific machine. Your numbers will differ; the process
should not.

> A pruning benchmark is easy to get wrong in a direction that flatters the method. Most of
> this document is about not doing that.

## Quick start

```bash
# One-time: fetch a model and dataset to measure against
python scripts/fetch_assets.py --all

# Original vs pruned, with accuracy
python bench.py --model_path <checkpoint> --arch <arch> \
    --method magnitude --sparsity 0.9 --device cpu --eval
```

Output is a single table comparing the dense model to the pruned one:

```
                 Original         Pruned           Reduction
----------------------------------------------------------------
Sparsity         0.00%            89.95%           -
Params           9.23 M           9.23 M           1.00x
Size (dense)     35.20 MiB        35.20 MiB        1.00x
Size (nonzero)   35.20 MiB        3.54 MiB         9.95x
MACs             606 M            606 M            1.00x
Latency          5.86 ms          5.50 ms          1.06x
Accuracy         92.95%           14.57%           -
```

| Flag | Purpose |
|---|---|
| `--method` | `magnitude`, `structured_conv`, `structured_mask` |
| `--sparsity` | target ratio, e.g. `0.9` |
| `--device` | device for the **latency** measurement — `cpu` by default |
| `--eval` | also measure accuracy (needs the dataset) |
| `--input_shape` | example input, default `3,32,32` |

## What each metric means

The two size rows are the ones people misread, so they are worth reading slowly.

| Metric | Meaning | Changed by unstructured? | Changed by structured? |
|---|---|---|---|
| **Sparsity** | fraction of weights that are exactly zero | **yes** | no — it removes them instead |
| **Params** | `numel()` across all parameters | no | **yes** |
| **Size (dense)** | what `torch.save` writes today | no | **yes** |
| **Size (nonzero)** | size *if zeros were free* — a ceiling, not a file size | **yes** | yes |
| **MACs** | multiply-accumulates for one forward pass | no | **yes** |
| **Latency** | measured wall-clock forward time | no | **yes** |
| **Accuracy** | task metric on the held-out split | yes (drops) | yes (drops) |

Two consequences worth internalising:

- **Unstructured pruning showing `1.00×` on MACs and latency is correct, not a bug.**
  Irregular sparsity cannot be skipped by a dense kernel, and looking up sparse indices
  costs more than the multiply it avoids. The win is compression, and only on hardware or
  in a format that can exploit it.
- **Structured pruning showing `0.00%` sparsity is also correct.** Nothing was zeroed; the
  tensors are physically smaller. Sparsity is the wrong lens for it.

If a benchmark ever reports a latency win for unstructured pruning, suspect the measurement
before believing the result.

## Protocol

Follow this to produce numbers worth publishing.

**1. Measure the dense baseline in the same run.** Not from a previous session, not from
another machine. `bench.py` does this automatically — both columns come from one process.

**2. Establish the noise floor before claiming a win.** Run the dense model's latency two or
three times. Consecutive runs typically differ by a few percent. **Any speedup smaller than
that spread is noise, and must be reported as noise**, not rounded up into a win.

**3. Measure latency on the deployment target, not the training device.** `--device cpu` is
the default because CPU inference is the closer analogue of a constrained deployment. A GPU
number answers a different question; if you report one, say so.

**4. Keep the input fixed.** Batch size 1 and a fixed shape, with warmup iterations before
timing (20 warmup / 100 timed by default). Without warmup you are measuring allocator and
kernel-selection overhead.

**5. Measure accuracy on the full held-out split.** A subset is fine for a smoke test and
misleading in a published table.

**6. Detach before measuring.** `Pruner.attach()` adds a forward-pre-hook that re-asserts
masks on every forward. That is correct during fine-tuning and pure overhead during
benchmarking — call `pruner.detach()` first. `bench.py` never attaches.

**7. Report the fine-tuning budget alongside recovered accuracy.** "Recovers to within 1
point" means nothing without the epochs, optimizer and schedule that got it there. Recovery
cost is part of the result.

**8. Record the environment.** Hardware, software versions, date and TinyP version. Two runs
of the same command on different machines are different data points, and a table without
provenance cannot be compared to anything.

## Interpreting results

### The central trade-off

| If you need | Prefer | Because |
|---|---|---|
| Maximum compression, and control of the runtime | unstructured (`magnitude`) | highest sparsity per point of accuracy, but needs a sparse format or sparse hardware to cash in |
| Lower latency on stock hardware | structured (`structured_conv`) | produces a smaller *dense* model — every kernel benefits, nothing special required |
| To measure a topology `structured_conv` refuses | `magnitude` or `structured_mask` | residual, grouped and branching graphs are rejected rather than silently corrupted |

### MACs and latency will not match

Expect latency reduction to be **smaller** than MAC reduction. Compute is not the only cost:
memory traffic, per-layer launch overhead and non-conv operations do not shrink with the
convolution arithmetic. A structured cut that halves MACs typically buys noticeably less
than 2× wall-clock.

Conversely, for a chain of convolutions, cutting a fraction `r` of channels reduces MACs by
roughly `(1 − r)²`, not `(1 − r)` — each layer's input *and* output shrink. A 30% cut is
close to a 2× MAC reduction.

### "Size (nonzero)" is a ceiling, not a file size

It assumes storing a zero is free. It never is: every sparse format spends bytes recording
*where* the nonzeros are, and at float32 that index overhead can exceed the values.

To find out what a sparsity level is really worth on disk, save the weights in the format
you would actually ship and compare file sizes. Expect the achievable number to sit well
below the theoretical one, and report both.

### Accuracy before and after fine-tuning are different claims

Aggressive pruning usually collapses accuracy immediately and recovers most of it with
retraining. Publishing only the recovered figure hides the cost; publishing only the
pre-recovery figure overstates the damage. Report both.

## Pitfalls

| Symptom | Likely cause |
|---|---|
| Unstructured pruning appears to speed the model up | measurement noise — check the dense-run spread |
| Pruned model is slower | hooks still attached (`pruner.detach()`), or the model moved device between runs |
| MACs differ from another tool | `torchprofile` traces BatchNorm and reductions at ATen level; the built-in fallback counter sees conv/linear only. Expect a small gap and never mix the two in one table |
| Exported checkpoint is not smaller after structured pruning | sliced tensors saved as views of the original storage rather than clones |
| GPU latency looks impossibly low | missing `torch.cuda.synchronize()` — CUDA calls are asynchronous |
| Second run is faster than the first | insufficient warmup, or thermal/frequency effects on a laptop |
| Accuracy is oddly high after pruning | evaluating the unpruned model — confirm sparsity in the same table |

## Recording results

Copy this into a results file and fill it in. Keep the shape identical across runs so
results are comparable and diffable.

```markdown
## Setup

| | |
|---|---|
| Model | <architecture, parameter count> |
| Checkpoint | <source> |
| Dataset | <split, number of samples> |
| CPU | <model, thread count> |
| GPU | <model, memory> — or "none" |
| Software | torch <v>, torchvision <v>, torchprofile <v>, Python <v> |
| Measured | <date>, TinyP <version> |

Noise floor: dense latency varied <a>–<b> ms across runs (~<n>%); treat any speedup below
~<n+small>× as no speedup.

## Dense baseline

| Metric | Value |
|---|---|
| Accuracy | |
| Parameters | |
| Size | |
| MACs | |
| Latency | |

## <method> — <granularity>, <sparsity>

| Metric | Original | Pruned | Ratio |
|---|---|---|---|
| Sparsity | | | — |
| Params | | | |
| Size (dense) | | | |
| Size (nonzero) | | | |
| MACs | | | |
| Latency | | | |
| Accuracy | | | — |
| **Accuracy after <n>-epoch fine-tune** | | | |

<One paragraph: what the numbers mean, including anything that did *not* improve.>

## Reproducing

<The exact commands, runnable from a clean checkout.>
```

## Before publishing numbers

- [ ] Dense baseline measured in the same run, on the same machine
- [ ] Noise floor established, and sub-noise differences reported as noise
- [ ] Latency device stated explicitly
- [ ] Accuracy on the full split, before *and* after fine-tuning, with the budget named
- [ ] `detach()` called before measuring
- [ ] Environment and date recorded
- [ ] Exact reproduction commands included
- [ ] Every metric that did **not** improve is shown, not omitted

That last one is the whole point. A benchmark that only reports the flattering rows is worse
than no benchmark, because it will be believed.

## See also

- [`docs/results.md`](docs/results.md) — this protocol applied end to end, with real numbers
- [`ROADMAP.md`](ROADMAP.md) — planned benchmarking work, including sweeping the full
  criterion × granularity × sparsity grid and reporting Pareto frontiers
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — how to add a method and prove it helps
