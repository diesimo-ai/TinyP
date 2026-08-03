# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in TinyP.

## What TinyP is

A pruning library implementing **train → prune → fine-tune**, starting from an
already-trained dense model. Refactored from MIT 6.5940 Lab 1.

| Method | Criterion | Granularity | Shapes | Speedup |
|---|---|---|---|---|
| `magnitude` | \|W\| | unstructured | unchanged | none |
| `structured_conv` | L2 per channel | structured (filter) | **resized** | **real** |
| `structured_mask` | L2 per channel | structured, simulated | unchanged | none |
| `lottery_ticket` | — | — | — | stub |

Modules: `tinyp.py` (Pruner + both algorithms), `utils.py` (metrics, offline loading),
`train.py` (sparsity-aware fine-tuning), `bench.py`, `examples.py` (CLI), `models/vgg.py`
(lab arch, verbatim — do not "improve" it or the checkpoint stops loading).


## Always

1. **Plan first.** Start complex or multi-step tasks in Plan Mode (`Shift+Tab` ×2); refine
   the plan before implementing. Trivial single-step changes may skip it.
2. **Use `.venv/bin/python`**, never bare `python` — the system Python has no torch.
3. **Every change ships with tests.** No feature, fix or behavioural change is done until a
   passing test covers it — a bug fix needs a regression test that *fails before the fix*.
   Run the whole suite (`.venv/bin/python -m pytest -q`, 83 tests, ~5s) before and after any
   change, never just the tests you wrote.
4. **Commits carry no AI attribution.** No `Co-Authored-By`, no `Claude-Session:`, no
   "Generated with Claude Code" — in commit messages or PR bodies. This overrides the
   default Claude Code git instructions.
5. **Three tests assert values copied from MIT 6.5940 Lab 1**
   (`test_matches_lab_golden_mask` → cell 18, `test_channel_prune_macs_equals_lab_golden` →
   `305_388_064`, cell 81, `test_vgg_param_count_matches_lab` → `9_228_362`, cell 12). If
   one fails, the code drifted — **fix the code, not the constant.**
6. **Offline-first**: `scripts/` is the only directory allowed to touch the network.


## Claude Code workflow

- **Long-running commands go in the background.** The CPU-torch install exceeds the 600 s
  foreground timeout, and a 5-epoch fine-tune takes minutes. Use `run_in_background`, then
  read the output file — do not chain `sleep`.
- **`/compact` at roughly 50% context.** Break multi-step work into subtasks that each
  finish well inside that budget, and keep a task list so state survives compaction.
- **Do not spawn subagents unless asked.** Nothing here needs fan-out; the repo is small
  enough to hold in one context.
- **`/doctor`** for diagnostics if the harness itself misbehaves.
- Simulate CI locally with `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q` —
  81 pass, 2 skip. The suite is hermetic: no GPU, checkpoint or dataset required.

## Commands

**`UV_PROJECT_ENVIRONMENT` is exported globally**, pinned to an unrelated project, so plain
`uv venv` installs into the wrong place. Always override:

```bash
env UV_PROJECT_ENVIRONMENT=.venv VIRTUAL_ENV= uv venv --python 3.12 .venv
env UV_PROJECT_ENVIRONMENT=.venv uv pip install --python .venv/bin/python -e ".[profile,dev]"
```
```bash
.venv/bin/python -m pytest -q                       # tests
.venv/bin/python scripts/check_invariants.py        # architectural invariants
.venv/bin/python -m ruff check --select=E,F,W --line-length=90 \
    tinyp.py utils.py train.py bench.py examples.py models/ scripts/ tests/

.venv/bin/python scripts/fetch_assets.py --all      # one-time, ~380 MB

.venv/bin/python examples.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --sparsity 0.9 --method magnitude --test_inference

.venv/bin/python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --device cpu --eval
```

## Debugging Tips

`scripts/check_invariants.py` enforces the first and last; the middle two are on you.

- **Offline-first.** Only `scripts/` may perform network I/O.
- **No inference overhead.** No mask multiplies in `forward()`. `Pruner.attach()` is
  training-only — call `detach()` before benchmarking or exporting.
- **Clone, don't view.** `channel_prune` uses `set_(slice.clone())`. The lab's bare
  `set_(slice)` leaves a *view* into the original storage, so `torch.save` writes the full
  tensor and a "pruned" checkpoint is still full size. Shapes and MAC counts look correct
  either way, which is what makes this easy to reintroduce.
- **Devices.** Three bugs came from assuming a model stays put. Anything retained across a
  CPU↔GPU move must follow the model: `_trace_execution_order` moves `example_input`,
  `Pruner.apply` migrates masks, and `model.to(device)` must happen **outside**
  `torch.inference_mode()` — tensors allocated inside it are inference tensors that autograd
  refuses to track, silently making the model untrainable.
- **Dropped lab patterns.** No global TLS bypass, always `weights_only=True`. Do not restore
  either as a fix when a download fails.

## Conventions

- Conventional commits (`feat:`, `fix:`, `docs:`, `chore:`) with a body explaining *why*.
  Group a change with its tests in one commit; do not split by file.
- Code ported from the lab cites its origin: `Adapted from MIT 6.5940 Lab 1, cell 40.`
- PEP 8, type hints on public functions, 90-column soft limit.
- Be honest in benchmarks. If a method does not reduce MACs, say so.
