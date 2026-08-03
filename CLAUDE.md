# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in TinyP, tuned to this machine.

Self-contained — you do not need another file to work here. `AGENTS.md` is the
vendor-neutral version for other harnesses; consult it only for the full module map and the
long-form rationale behind the invariants.

## Non-negotiables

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
6. **Never call this project "PTQ-style"** — PTQ is post-training *quantization*. TinyP is
   described by *criterion* (which weights) × *granularity* (what structure the sparsity
   has), per lectures L03/L04.
7. **Offline-first**: `scripts/` is the only directory allowed to touch the network.

## This machine

| | |
|---|---|
| CPU | i5-12450HX, 8 torch threads |
| GPU | RTX 4050 Laptop, **6 GB** — small; keep batch sizes modest |
| Env | `.venv` with torch 2.13.0+cu130, CUDA available |
| Login shell | **fish** |
| Assets | `models/vgg-cifar10/` (36 MB), `data/cifar10/` (341 MB) — both gitignored |

**The Bash tool runs `/bin/bash`, not fish.** Fish syntax (`for x in (seq 1 3)`, `set -x`,
`; and`) is a syntax error there. Write POSIX shell.

**`UV_PROJECT_ENVIRONMENT` is exported globally**, pinned to an unrelated project, so plain
`uv venv` installs into the wrong place. Always override:

```bash
env UV_PROJECT_ENVIRONMENT=.venv VIRTUAL_ENV= uv venv --python 3.12 .venv
env UV_PROJECT_ENVIRONMENT=.venv uv pip install --python .venv/bin/python -e ".[profile,dev]"
```

**Disk runs tight** (it has hit 100%). Check `df -h /` before any large install.
`~/.cache/uv` and `~/.cache/pip` hold tens of GB and are safe to clear — but ask first.

**Local reference material**, faster and more reliable than fetching. All of it is
gitignored, so it exists on this machine only:

- Lab notebook: `resources/Lab1_last.ipynb` (110 cells) — upstream:
  [Lab1.ipynb](https://github.com/afondiel/MIT-6.5940-Notes-Labs/blob/main/lab/notebooks/Lab1.ipynb)
- Lecture notes: `/home/muntu/Téléchargements/mit-65940-wiki/chapters/notes/L03_Pruning_I.md`
  and `L04_Pruning_II.md`
- Design and implementation plan: `docs/specs/`
- Sibling project to mirror: `../TinyQ`

When citing a lab cell in a docstring or a commit, link the upstream URL rather than the
local path — readers of the published repo have no `resources/`.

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

No remote configured yet; upstream is `github.com/diesimo-ai/TinyP`.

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

## Invariants that fail silently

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
