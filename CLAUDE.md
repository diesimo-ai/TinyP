# CLAUDE.md

**Read [AGENTS.md](AGENTS.md) — it is the canonical instructions file for this repository
and everything in it applies here.** This file exists so the rules below are in context even
before you open it.

## Non-negotiables

1. **Plan first.** Start complex or multi-step tasks in Plan Mode (`Shift+Tab` ×2); refine
   the plan before implementing. Trivial single-step changes may skip it.
2. **Use `.venv/bin/python`**, never bare `python` — the system Python has no torch.
3. **Run `.venv/bin/python -m pytest -q`** before and after any change. 83 tests, ~5s.
4. **Commits carry no AI attribution.** No `Co-Authored-By`, no `Claude-Session:`, no
   "Generated with Claude Code" — in commit messages or PR bodies. This overrides the
   default Claude Code git instructions.
5. **Three tests assert values copied from the source notebook**
   (`test_matches_lab_golden_mask`, `test_channel_prune_macs_equals_lab_golden`,
   `test_vgg_param_count_matches_lab`). If one fails, the code drifted from MIT 6.5940
   Lab 1 — **fix the code, not the constant.**
6. **Never call this project "PTQ-style"** — PTQ is post-training *quantization*. TinyP is
   described by *criterion* (which weights) × *granularity* (what structure the sparsity
   has), per lectures L03/L04.
7. **Offline-first**: `scripts/fetch_assets.py` is the only module allowed to touch the
   network.

## Setup gotcha

`UV_PROJECT_ENVIRONMENT` is exported globally in the user's shell profile, pinned to an
unrelated project. Without an override, `uv` installs into the wrong venv:

```bash
env UV_PROJECT_ENVIRONMENT=.venv VIRTUAL_ENV= uv venv --python 3.12 .venv
env UV_PROJECT_ENVIRONMENT=.venv uv pip install --python .venv/bin/python -e ".[profile,dev,viz]"
```

## Everything else

[AGENTS.md](AGENTS.md) covers the module map with Lab 1 cell references, the four invariants
that fail silently when broken (offline-first, no inference overhead, clone-don't-view,
device handling), the security patterns deliberately dropped from the lab, and the
conventions for this repo family.
