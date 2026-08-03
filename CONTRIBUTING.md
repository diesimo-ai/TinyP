# Contributing to TinyP

Thank you for your interest in contributing to TinyP! This document outlines the process for
contributing to this project.

## Getting Started

1. Fork the repository
2. Clone your fork:

```bash
git clone https://github.com/diesimo-ai/TinyP.git
cd TinyP
```

3. Install dependencies:

```bash
# uv (recommended)
uv venv --python 3.12
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
uv pip install -e ".[profile,dev]"

# or pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The commands below assume the environment is activated. If you would rather not activate
it, call the interpreter directly: `.venv/bin/python …`

4. Download the assets used by the examples and benchmarks — TinyP never downloads anything
   on its own:

```bash
python scripts/fetch_assets.py --all   # VGG checkpoint (35 MB) + CIFAR-10 (170 MB)
```

> [!NOTE]
> If `uv venv` complains that a virtual environment already exists somewhere unexpected,
> you have `UV_PROJECT_ENVIRONMENT` exported globally. Override it for the command:
> `env UV_PROJECT_ENVIRONMENT=.venv VIRTUAL_ENV= uv venv --python 3.12 .venv`

## Development Process

1. Create a new branch:

```bash
git checkout -b feature/your-feature-name
```

2. Make your changes
3. Run everything CI runs, before you push:

```bash
python scripts/check_invariants.py    # architectural invariants
python -m ruff check --select=E,F,W --line-length=90 \
    tinyp.py utils.py train.py bench.py examples.py models/ scripts/ tests/
python -m pytest -q                   # 83 tests, ~5s
```

4. Commit your changes using [Conventional Commits](https://www.conventionalcommits.org/):

```bash
git add .
git commit -m "feat: brief description of your changes"
```

Use `feat:`, `fix:`, `docs:`, `test:`, `refactor:` or `chore:`, and explain *why* in the
body, not just what.

## Every change ships with tests

**No feature, fix or behavioural change is ready for a PR until it is covered by a test that
passes.** This is not negotiable, and it is the single most important rule in this document.

- A **new feature** gets tests for its contract: the target behaviour, the shape/type
  guarantees it makes, and every input it is expected to reject.
- A **bug fix** gets a regression test that reproduces the exact failing path — one that
  fails before your fix and passes after. A test that merely asserts the corrected output,
  without exercising the route that broke, does not count.
- A **refactor** keeps the existing suite green without loosening any assertion. If you had
  to weaken a test to make a refactor pass, the refactor changed behaviour.

Run the full suite before pushing, not just the tests you wrote:

```bash
python -m pytest -q
```

State in the PR description what you tested and how. "Tested manually" is not sufficient for
anything that ships.

## Things that will fail CI

Three rules are machine-enforced. Please check them before opening a PR.

### 1. Do not edit the golden constants

Three tests assert values taken directly from MIT 6.5940 Lab 1. They exist to catch drift
from the reference implementation:

| Test | Value | Lab source |
|---|---|---|
| `test_matches_lab_golden_mask` | the exact 5×5 bool mask | cell 18 |
| `test_channel_prune_macs_equals_lab_golden` | `305_388_064` MACs at ratio 0.3 | cell 81 |
| `test_vgg_param_count_matches_lab` | `9_228_362` parameters | cell 12 |

**If one of these fails, your change broke fidelity to the lab — fix the code, not the
constant.** If you believe the constant itself is wrong, say so explicitly in the PR with
your reasoning; it should never be adjusted quietly to make a build green.

### 2. Offline-first

`scripts/` is the only directory permitted to perform network I/O. Nothing reachable from
`import tinyp` may download anything, so users can run TinyP on an air-gapped machine and
benchmarks are never at the mercy of a flaky host.

### 3. Two security patterns stay dropped

The source notebook disables TLS verification globally
(`ssl._create_default_https_context = ssl._create_unverified_context`) and relies on
permissive `torch.load` unpickling. Both were Colab conveniences with real cost and are not
carried over. Always pass `weights_only=True`; never disable certificate verification.

Rules 2 and 3 are enforced by `scripts/check_invariants.py`, which parses the AST rather
than grepping — several docstrings quote the banned patterns in order to explain why they
were dropped.

## Coding Standards

- Follow PEP 8, 90-column soft limit
- Add docstrings for new functions/classes
- Include type hints on public functions
- Keep functions focused and single-purpose
- Code ported from the lab carries a docstring line citing its origin, e.g.
  `Adapted from MIT 6.5940 Lab 1, cell 40.`
- Prefer a regression test that reproduces the exact failing path over one that merely
  asserts the fix

## Adding a Pruning Method

TinyP describes every method on two axes, following the course taxonomy. Say which yours is
in the PR description:

- **Criterion** — *which* weights to remove (magnitude `|W|`, Taylor, Hessian, …)
- **Granularity** — *what structure* the sparsity has (unstructured, structured, block-wise
  N:M). This is what determines whether a speedup is possible at all.

To add one:

1. Add the name to `_METHODS` in `tinyp.py`
2. Implement a `Pruner._prune_<name>` method
3. Dispatch to it in `Pruner.prune()`
4. Add it to the `--method` choices in `examples.py` and `bench.py`
5. Add tests covering the target sparsity, the shape contract (does it resize tensors?) and
   any architecture it should refuse
6. Add a row to the criterion × granularity table in `README.md` and an entry in
   `CHANGELOG.md`

**Be honest about what it delivers.** Measure it with the protocol in
[BENCHMARK.md](BENCHMARK.md) and report every metric, including the ones that did not
improve. If a method does not reduce MACs, its table row says so. TinyP reports that unstructured pruning gives no speedup because that is true, and a
benchmark that flatters a method is worse than no benchmark.

If your method physically resizes tensors, it must go through `_resolve_conv_chain`, and it
must **refuse** topologies it cannot handle rather than silently producing a corrupt model.

## Pull Request Process

1. Update documentation if needed — `README.md` for user-facing changes, `AGENTS.md` for
   anything future contributors or coding agents need to know
2. Add an entry to `CHANGELOG.md` under `## [Unreleased]`
3. Push to your fork and submit a pull request
4. Wait for review and address any feedback

Focus on one feature per PR, and maintain backward compatibility of the public API
(`Pruner`, `load_model`, `finetune`).

## Bug Reports

Please include:

- Python version and PyTorch version (`python -c "import torch; print(torch.__version__)"`)
- The model and architecture being pruned
- The exact command or code, including `--method` and `--sparsity`
- Steps to reproduce
- Expected vs actual behaviour
- The full traceback

If you hit `UnsupportedTopologyError`, that is usually TinyP working as intended —
`structured_conv` refuses residual, grouped and branching architectures. Try `magnitude` or
`structured_mask`, and open an issue if you think the topology should be supported.

## Feature Requests

- Check the [Roadmap](ROADMAP.md) first
- Describe the use case clearly
- Explain the benefits, and for a new pruning method state its criterion and granularity
- Consider implementation complexity, and whether the speedup or compression claim can be
  measured with the protocol in [BENCHMARK.md](BENCHMARK.md)

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
