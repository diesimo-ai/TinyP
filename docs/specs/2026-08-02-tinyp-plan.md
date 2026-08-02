# TinyP v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build TinyP — a post-training pruning library for PyTorch — by generalizing MIT 6.5940 Lab 1 into a reusable module that mirrors TinyQ's structure.

**Architecture:** Flat root modules. `tinyp.py` holds the `Pruner` facade plus two pruning algorithms (unstructured masking, structured channel removal). `utils.py` holds metrics and model I/O shared by `tinyp.py` and `bench.py`. `train.py` holds the opt-in sparsity-aware fine-tuning loop. Unstructured pruning zeroes weights in place and retains masks; structured pruning physically resizes tensors via an execution-order chain resolver that refuses topologies it cannot handle.

**Tech Stack:** PyTorch 2.x, torchvision, pytest, uv. `torchprofile` and `transformers` optional.

## Global Constraints

- Python ≥ 3.10. Environment managed by `uv`; `requirements.txt` shipped as a pip mirror.
- **Offline-first:** no module reachable from `import tinyp`, `import bench`, or `import examples` may perform network I/O. Downloads live only in `scripts/fetch_assets.py`.
- **No inference overhead:** a pruned model's forward pass must cost no more than the original. No mask multiplies in `forward()`.
- **Commits are authored by the repo author.** No `Co-Authored-By` trailers, no generated-by attribution, in any commit message.
- Every function ported from the lab carries a docstring line citing its origin, e.g. `Adapted from MIT 6.5940 Lab 1, cell 40.`
- **Two lab patterns are deliberately not carried over:** the notebook's global TLS-verification bypass (`ssl._create_unverified_context`) and permissive `torch.load` unpickling. Always `weights_only=True`; never disable certificate verification. Both were Colab conveniences with real security cost, and the checkpoint host serves a valid certificate.
- PEP 8, type hints on all public functions.
- Golden lab values: dense VGG-CIFAR10 = 9,228,362 params; `torchprofile` MACs at 30% channel pruning = `305_388_064`; conv+linear-only MACs = dense `605_754_368`, pruned `305_097_920`.

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` / `requirements.txt` | dependency declaration (uv + pip) |
| `models/vgg.py` | lab VGG-CIFAR10 reference architecture |
| `models/__init__.py` | `build(arch)` registry |
| `utils.py` | metrics (sparsity, params, size, MACs, latency), logging, model loading, inference helpers |
| `tinyp.py` | `Pruner` facade, `fine_grained_prune`, chain resolver, `channel_prune` |
| `train.py` | `train`, `evaluate`, `finetune` — sparsity-aware |
| `scripts/fetch_assets.py` | the only network-touching code |
| `examples.py` | CLI |
| `bench.py` | original vs pruned comparison table |
| `tests/` | pytest, incl. lab golden checks |

---

### Task 1: Project scaffolding and environment

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `LICENSE`, `models/.gitkeep`, `logs/.gitkeep`, `tests/__init__.py`

**Interfaces:**
- Consumes: nothing
- Produces: a `.venv` where `import torch`, `import torchvision`, `import pytest` all succeed

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "tinyp"
version = "0.1.0"
description = "A lightweight post-training pruning module for PyTorch models"
readme = "README.md"
requires-python = ">=3.10"
license = { text = "MIT" }
authors = [{ name = "Afonso Diela" }]
dependencies = [
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "numpy>=1.24.0",
    "tqdm>=4.65.0",
    "psutil>=5.9.0",
]

[project.optional-dependencies]
hf = ["transformers>=4.40.0", "datasets>=2.18.0"]
profile = ["torchprofile>=0.0.4"]
viz = ["matplotlib>=3.7.0"]
dev = ["pytest>=8.0.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
filterwarnings = ["ignore::DeprecationWarning"]
```

- [ ] **Step 2: Write `requirements.txt`** (pip mirror of the core deps)

```
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24.0
tqdm>=4.65.0
psutil>=5.9.0

# optional: pip install -r requirements.txt torchprofile transformers matplotlib pytest
```

- [ ] **Step 3: Write `LICENSE`** — MIT, `Copyright (c) 2026 Afonso Diela`. Copy the body verbatim from `/home/muntu/Work/Lab/projects/TinyQ/LICENSE`, changing only the year.

- [ ] **Step 4: Create the venv and install**

```bash
uv venv --python 3.12
uv pip install -e ".[profile,dev,viz]"
```

- [ ] **Step 5: Verify the environment**

Run:
```bash
.venv/bin/python -c "import torch, torchvision, pytest, torchprofile; print(torch.__version__, torch.cuda.is_available())"
```
Expected: a version string and `True` (RTX 4050 present).

- [ ] **Step 6: Create empty dirs and commit**

```bash
mkdir -p models logs data tests scripts
touch models/.gitkeep logs/.gitkeep tests/__init__.py
git add pyproject.toml requirements.txt LICENSE models/.gitkeep logs/.gitkeep tests/__init__.py
git commit -m "chore: project scaffolding, uv deps, MIT license"
```

---

### Task 2: Metrics in `utils.py`

**Files:**
- Create: `utils.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `Byte, KiB, MiB, GiB` (int constants, bit-based)
  - `get_sparsity(tensor: torch.Tensor) -> float`
  - `get_model_sparsity(model: nn.Module) -> float`
  - `get_num_parameters(model: nn.Module, count_nonzero_only: bool = False) -> int`
  - `get_model_size(model: nn.Module, data_width: int = 32, count_nonzero_only: bool = False) -> int` (bits)
  - `get_model_macs(model: nn.Module, inputs: torch.Tensor) -> int`
  - `count_macs_fallback(model: nn.Module, inputs: torch.Tensor) -> int`
  - `measure_latency(model, dummy_input, n_warmup: int = 20, n_test: int = 100) -> float` (seconds)
  - `setup_logging(name: str, log_dir: str = "logs") -> logging.Logger`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_metrics.py
import torch
import torch.nn as nn
import pytest

from utils import (
    get_sparsity, get_model_sparsity, get_num_parameters, get_model_size,
    count_macs_fallback, get_model_macs, measure_latency, MiB,
)


def test_get_sparsity_counts_zeros():
    t = torch.tensor([0.0, 1.0, 0.0, 2.0])
    assert get_sparsity(t) == pytest.approx(0.5)


def test_get_model_sparsity_spans_all_params():
    m = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        m.weight.zero_()
        m.weight[0, 0] = 1.0
    assert get_model_sparsity(m) == pytest.approx(7 / 8)


def test_count_nonzero_only_shrinks_reported_size():
    m = nn.Linear(100, 100, bias=False)
    with torch.no_grad():
        m.weight.zero_()
    assert get_num_parameters(m, count_nonzero_only=False) == 10_000
    assert get_num_parameters(m, count_nonzero_only=True) == 0
    assert get_model_size(m, data_width=32) == 10_000 * 32


def test_fallback_mac_counter_is_exact_for_conv():
    # out (1,8,4,4) * in_channels 3 * 3x3 kernel = 8*4*4*3*9 = 3456
    m = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
    assert count_macs_fallback(m, torch.randn(1, 3, 4, 4)) == 3456


def test_fallback_mac_counter_is_exact_for_linear():
    assert count_macs_fallback(nn.Linear(10, 5), torch.randn(1, 10)) == 50


def test_fallback_mac_counter_respects_groups():
    # depthwise: groups == in_channels -> in_channels/groups == 1
    m = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, bias=False)
    assert count_macs_fallback(m, torch.randn(1, 8, 4, 4)) == 8 * 4 * 4 * 1 * 9


def test_get_model_macs_agrees_with_fallback_within_one_percent():
    m = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1))
    x = torch.randn(1, 3, 16, 16)
    assert get_model_macs(m, x) == pytest.approx(count_macs_fallback(m, x), rel=0.01)


def test_measure_latency_returns_positive_seconds():
    m = nn.Linear(64, 64)
    assert measure_latency(m, torch.randn(1, 64), n_warmup=2, n_test=5) > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'utils'`

- [ ] **Step 3: Implement the metrics half of `utils.py`**

```python
"""Model-analysis metrics and I/O helpers for TinyP.

Metric functions are adapted from MIT 6.5940 Lab 1, cells 16 and 94.
"""
import logging
import os
import time
from typing import Optional

import torch
import torch.nn as nn

# Size units, expressed in bits (lab convention, cell 16).
Byte = 8
KiB = 1024 * Byte
MiB = 1024 * KiB
GiB = 1024 * MiB


def setup_logging(name: str, log_dir: str = "logs") -> logging.Logger:
    """Configure a file + stream logger. Mirrors TinyQ's setup_logging."""
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, f"{name}.log")),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(name)


def get_sparsity(tensor: torch.Tensor) -> float:
    """sparsity = #zeros / #elements. Adapted from MIT 6.5940 Lab 1, cell 16."""
    return 1 - float(tensor.count_nonzero()) / tensor.numel()


def get_model_sparsity(model: nn.Module) -> float:
    """Sparsity across every parameter. Adapted from MIT 6.5940 Lab 1, cell 16."""
    num_nonzeros, num_elements = 0, 0
    for param in model.parameters():
        num_nonzeros += param.count_nonzero()
        num_elements += param.numel()
    return 1 - float(num_nonzeros) / num_elements


def get_num_parameters(model: nn.Module, count_nonzero_only: bool = False) -> int:
    """Total parameter count. Adapted from MIT 6.5940 Lab 1, cell 16."""
    total = 0
    for param in model.parameters():
        total += param.count_nonzero() if count_nonzero_only else param.numel()
    return int(total)


def get_model_size(model: nn.Module, data_width: int = 32,
                   count_nonzero_only: bool = False) -> int:
    """Model size in bits. Adapted from MIT 6.5940 Lab 1, cell 16."""
    return get_num_parameters(model, count_nonzero_only) * data_width


def count_macs_fallback(model: nn.Module, inputs: torch.Tensor) -> int:
    """Count Conv2d/Linear MACs with forward hooks — pure PyTorch, no deps.

    Counts only conv and linear multiply-accumulates for a single sample, so it
    will read slightly lower than torchprofile, which also traces BatchNorm and
    reduction ops at the ATen level.
    """
    total = 0
    handles = []

    def conv_hook(module: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        nonlocal total
        out_elems_per_sample = out.numel() // out.shape[0]
        k = 1
        for dim in module.kernel_size:
            k *= dim
        total += out_elems_per_sample * (module.in_channels // module.groups) * k

    def linear_hook(module: nn.Linear, _inp, out: torch.Tensor) -> None:
        nonlocal total
        out_elems_per_sample = out.numel() // out.shape[0]
        total += out_elems_per_sample * module.in_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(inputs)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return int(total)


def get_model_macs(model: nn.Module, inputs: torch.Tensor) -> int:
    """MACs via torchprofile when installed, else the built-in hook counter."""
    try:
        from torchprofile import profile_macs
    except ImportError:
        return count_macs_fallback(model, inputs)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return int(profile_macs(model, inputs))
    finally:
        model.train(was_training)


@torch.no_grad()
def measure_latency(model: nn.Module, dummy_input: torch.Tensor,
                    n_warmup: int = 20, n_test: int = 100) -> float:
    """Average forward latency in seconds. Adapted from MIT 6.5940 Lab 1, cell 94."""
    model.eval()
    for _ in range(n_warmup):
        model(dummy_input)
    if dummy_input.is_cuda:
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(n_test):
        model(dummy_input)
    if dummy_input.is_cuda:
        torch.cuda.synchronize()
    return (time.time() - start) / n_test
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_metrics.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add utils.py tests/test_metrics.py
git commit -m "feat: add model metrics — sparsity, params, size, MACs, latency

MAC counting uses torchprofile when available and falls back to a
forward-hook counter that needs no dependency beyond torch."
```

---

### Task 3: VGG reference architecture and registry

**Files:**
- Create: `models/vgg.py`, `models/__init__.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `models.vgg.VGG` — `nn.Module` with `.backbone` (`nn.Sequential`) and `.classifier` (`nn.Linear`)
  - `models.build(arch: str, **kwargs) -> nn.Module`
  - `models.ARCH_REGISTRY: dict[str, Callable[..., nn.Module]]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_models.py
import torch

from models import build, ARCH_REGISTRY


def test_vgg_is_registered():
    assert "vgg" in ARCH_REGISTRY


def test_vgg_param_count_matches_lab():
    # Golden value for the lab's VGG-CIFAR10.
    assert sum(p.numel() for p in build("vgg").parameters()) == 9_228_362


def test_vgg_forward_shape():
    out = build("vgg")(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_vgg_backbone_has_eight_convs():
    import torch.nn as nn
    convs = [m for m in build("vgg").backbone if isinstance(m, nn.Conv2d)]
    assert len(convs) == 8


def test_build_rejects_unknown_arch():
    import pytest
    with pytest.raises(KeyError, match="unknown"):
        build("unknown")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'models'`

- [ ] **Step 3: Implement `models/vgg.py`**

```python
"""VGG-CIFAR10 reference architecture.

Verbatim from MIT 6.5940 Lab 1, cell 12. Kept unchanged so the lab's
pretrained checkpoint loads with strict=True.
"""
from collections import OrderedDict, defaultdict

import torch
import torch.nn as nn


class VGG(nn.Module):
    """8-conv VGG for 32x32 CIFAR-10 inputs. 9,228,362 parameters."""

    ARCH = [64, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        layers = []
        counts = defaultdict(int)

        def add(name: str, layer: nn.Module) -> None:
            layers.append((f"{name}{counts[name]}", layer))
            counts[name] += 1

        in_channels = 3
        for x in self.ARCH:
            if x != "M":
                add("conv", nn.Conv2d(in_channels, x, 3, padding=1, bias=False))
                add("bn", nn.BatchNorm2d(x))
                add("relu", nn.ReLU(True))
                in_channels = x
            else:
                add("pool", nn.MaxPool2d(2))

        self.backbone = nn.Sequential(OrderedDict(layers))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)      # [N, 3, 32, 32] -> [N, 512, 2, 2]
        x = x.mean([2, 3])        # global average pool -> [N, 512]
        return self.classifier(x)
```

- [ ] **Step 4: Implement `models/__init__.py`**

```python
"""Architecture registry for offline model construction."""
from typing import Callable, Dict

import torch.nn as nn

from .vgg import VGG

ARCH_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "vgg": VGG,
}


def build(arch: str, **kwargs) -> nn.Module:
    """Instantiate a registered architecture with random weights."""
    if arch not in ARCH_REGISTRY:
        raise KeyError(
            f"unknown architecture {arch!r}. Registered: {sorted(ARCH_REGISTRY)}"
        )
    return ARCH_REGISTRY[arch](**kwargs)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_models.py -v`
Expected: 5 passed. If `test_vgg_param_count_matches_lab` fails, the architecture drifted from the lab — fix `models/vgg.py`, not the test.

- [ ] **Step 6: Commit**

```bash
git add models/ tests/test_models.py
git commit -m "feat: add VGG-CIFAR10 reference arch and model registry"
```

---

### Task 4: `fine_grained_prune` with the lab's golden mask

**Files:**
- Create: `tinyp.py`
- Test: `tests/test_unstructured.py`

**Interfaces:**
- Consumes: `utils.get_sparsity`
- Produces: `tinyp.fine_grained_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor` — zeroes `tensor` **in place** and returns a bool mask (`True` = keep).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_unstructured.py
import torch
import pytest

from tinyp import fine_grained_prune
from utils import get_sparsity


LAB_TENSOR = torch.tensor([
    [-0.46, -0.40, 0.39, 0.19, 0.37],
    [0.00, 0.40, 0.17, -0.15, 0.16],
    [-0.20, -0.23, 0.36, 0.25, 0.03],
    [0.24, 0.41, 0.07, 0.13, -0.15],
    [0.48, -0.09, -0.36, 0.12, 0.45],
])
LAB_MASK = torch.tensor([
    [True, True, False, False, False],
    [False, True, False, False, False],
    [False, False, False, False, False],
    [False, True, False, False, False],
    [True, False, False, False, True],
])


def test_matches_lab_golden_mask():
    """Golden vector from MIT 6.5940 Lab 1, cell 18, at target_sparsity=0.75."""
    mask = fine_grained_prune(LAB_TENSOR.clone(), sparsity=0.75)
    assert torch.equal(mask, LAB_MASK)


def test_zeroes_tensor_in_place():
    t = LAB_TENSOR.clone()
    fine_grained_prune(t, sparsity=0.75)
    assert get_sparsity(t) == pytest.approx(0.76, abs=0.01)


def test_sparsity_one_zeroes_everything():
    t = torch.randn(10, 10)
    mask = fine_grained_prune(t, sparsity=1.0)
    assert t.count_nonzero() == 0
    assert mask.count_nonzero() == 0


def test_sparsity_zero_is_a_no_op():
    t = torch.randn(10, 10)
    original = t.clone()
    mask = fine_grained_prune(t, sparsity=0.0)
    assert torch.equal(t, original)
    assert bool(mask.all())


def test_sparsity_is_clamped_to_unit_interval():
    t = torch.randn(4, 4)
    assert bool(fine_grained_prune(t.clone(), sparsity=-1.0).all())
    assert fine_grained_prune(t.clone(), sparsity=2.0).count_nonzero() == 0


def test_keeps_largest_magnitude_weights():
    t = torch.tensor([[0.1, -0.9, 0.2, 0.8]])
    mask = fine_grained_prune(t.clone(), sparsity=0.5)
    assert torch.equal(mask, torch.tensor([[False, True, False, True]]))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_unstructured.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tinyp'`

- [ ] **Step 3: Create `tinyp.py` with the module header and `fine_grained_prune`**

```python
"""TinyP — a lightweight post-training pruning module for PyTorch models.

Refactored from MIT 6.5940 (TinyML and Efficient Deep Learning Computing),
Lab 1: Pruning. https://hanlab.mit.edu/courses
"""
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from utils import get_sparsity, setup_logging

__all__ = ["Pruner", "fine_grained_prune", "UnsupportedTopologyError"]


class UnsupportedTopologyError(RuntimeError):
    """Raised when structured pruning cannot safely handle a model's graph."""


@torch.no_grad()
def fine_grained_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Magnitude-based pruning of a single tensor, in place.

    Adapted from MIT 6.5940 Lab 1, cell 40.

    Args:
        tensor: weight of a conv or fc layer. Modified in place.
        sparsity: fraction of elements to zero, clamped to [0, 1].

    Returns:
        Bool mask, ``True`` where the weight is kept.
    """
    sparsity = min(max(0.0, sparsity), 1.0)
    if sparsity == 1.0:
        tensor.zero_()
        return torch.zeros_like(tensor, dtype=torch.bool)
    if sparsity == 0.0:
        return torch.ones_like(tensor, dtype=torch.bool)

    num_elements = tensor.numel()
    num_zeros = round(num_elements * sparsity)
    importance = tensor.abs()
    threshold = torch.kthvalue(importance.flatten(), num_zeros)[0]
    mask = importance > threshold

    tensor.mul_(mask)
    return mask
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_unstructured.py -v`
Expected: 6 passed. `test_matches_lab_golden_mask` is the refactor guard — if it fails, the port drifted from the notebook.

- [ ] **Step 5: Commit**

```bash
git add tinyp.py tests/test_unstructured.py
git commit -m "feat: add fine_grained_prune with the lab's golden mask test"
```

---

### Task 5: `Pruner` facade — magnitude pruning, masks, hooks

**Files:**
- Modify: `tinyp.py` (append)
- Test: `tests/test_pruner.py`

**Interfaces:**
- Consumes: `tinyp.fine_grained_prune`, `utils.get_sparsity`, `utils.setup_logging`
- Produces:
  - `Pruner(model: nn.Module, logger=None)`
  - `.prune(sparsity=0.9, method="magnitude", layer_types=("Conv2d","Linear"), scope="layer", sparsity_dict=None, exclude=None, example_input=None) -> nn.Module`
  - `.masks: Dict[str, torch.Tensor]`
  - `.apply(model=None) -> None`
  - `.attach(model=None) -> None` / `.detach() -> None`
  - `.summary() -> list[dict]`
  - `.export(path: str, model=None) -> None`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_pruner.py
import torch
import torch.nn as nn
import pytest

from tinyp import Pruner
from utils import get_sparsity
from models import build


def _tiny_model():
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 4 * 4, 10))


def test_layer_scope_hits_target_per_layer():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.5, method="magnitude")
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            assert get_sparsity(module.weight) == pytest.approx(0.5, abs=0.02)


def test_global_scope_hits_target_overall_not_per_layer():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.5, method="magnitude", scope="global")
    weights = torch.cat([m.weight.flatten() for m in model.modules()
                         if isinstance(m, (nn.Conv2d, nn.Linear))])
    assert get_sparsity(weights) == pytest.approx(0.5, abs=0.02)


def test_sparsity_dict_overrides_uniform_sparsity():
    model = build("vgg")
    pruner = Pruner(model)
    pruner.prune(sparsity=0.0, method="magnitude",
                 sparsity_dict={"backbone.conv7.weight": 0.9})
    assert get_sparsity(model.backbone.conv7.weight) == pytest.approx(0.9, abs=0.01)
    assert get_sparsity(model.backbone.conv0.weight) == pytest.approx(0.0, abs=0.01)


def test_exclude_skips_named_modules():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.9, method="magnitude", exclude=("3",))
    assert get_sparsity(model[3].weight) == pytest.approx(0.0, abs=0.01)


def test_layer_types_filter_restricts_what_is_pruned():
    model = _tiny_model()
    Pruner(model).prune(sparsity=0.9, method="magnitude", layer_types=("Linear",))
    assert get_sparsity(model[0].weight) == pytest.approx(0.0, abs=0.01)
    assert get_sparsity(model[3].weight) == pytest.approx(0.9, abs=0.02)


def test_masks_are_recorded_for_pruned_params():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    assert set(pruner.masks) == {"0.weight", "3.weight"}
    assert pruner.masks["0.weight"].dtype == torch.bool


def test_apply_restores_sparsity_after_weights_are_disturbed():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    with torch.no_grad():
        model[0].weight.add_(1.0)          # resurrect every pruned weight
    assert get_sparsity(model[0].weight) < 0.1
    pruner.apply()
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)


def test_masks_survive_optimizer_steps_when_attached():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    pruner.attach()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(2, 3, 4, 4)).sum().backward()
        optimizer.step()
    model(torch.randn(2, 3, 4, 4))          # forward_pre_hook re-asserts masks
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)


def test_detach_removes_hooks():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    pruner.attach()
    pruner.detach()
    with torch.no_grad():
        model[0].weight.add_(1.0)
    model(torch.randn(2, 3, 4, 4))
    assert get_sparsity(model[0].weight) < 0.1


def test_summary_reports_one_row_per_pruned_layer():
    model = _tiny_model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    rows = pruner.summary()
    assert len(rows) == 2
    assert {"name", "shape", "sparsity", "nonzeros"} <= set(rows[0])


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="Supported methods"):
        Pruner(_tiny_model()).prune(method="nonsense")


def test_lottery_ticket_is_an_explicit_stub():
    with pytest.raises(NotImplementedError, match="iterative magnitude"):
        Pruner(_tiny_model()).prune(method="lottery_ticket")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_pruner.py -v`
Expected: FAIL — `ImportError: cannot import name 'Pruner'`

- [ ] **Step 3: Append the `Pruner` class to `tinyp.py`**

```python
_METHODS = ("magnitude", "structured_conv", "structured_mask", "lottery_ticket")


class Pruner:
    """Post-training pruning facade.

    Unstructured methods zero weights in place and retain masks, so a pruned
    model has exactly the original forward cost. Structured methods physically
    resize tensors (see ``channel_prune``).
    """

    def __init__(self, model: nn.Module, logger=None) -> None:
        self.model = model
        self.masks: Dict[str, torch.Tensor] = {}
        self.method: Optional[str] = None
        self._handles: list = []
        self.logger = setup_logging("pruner", "logs")
        self.main_logger = logger
        if self.main_logger:
            self.main_logger.info("Pruner object created")

    # -- selection ---------------------------------------------------------

    def _target_params(self, layer_types: Sequence[str],
                       exclude: Optional[Sequence[str]]) -> list:
        """Yield ``(param_name, module, param)`` for every prunable weight."""
        exclude = tuple(exclude or ())
        wanted = tuple(layer_types)
        targets = []
        for mod_name, module in self.model.named_modules():
            if type(module).__name__ not in wanted:
                continue
            if any(token in mod_name for token in exclude):
                continue
            if not hasattr(module, "weight") or module.weight is None:
                continue
            targets.append((f"{mod_name}.weight", module, module.weight))
        return targets

    # -- public API --------------------------------------------------------

    def prune(self, sparsity: float = 0.9, method: str = "magnitude",
              layer_types: Sequence[str] = ("Conv2d", "Linear"),
              scope: str = "layer",
              sparsity_dict: Optional[Dict[str, float]] = None,
              exclude: Optional[Sequence[str]] = None,
              example_input: Optional[torch.Tensor] = None) -> nn.Module:
        """Prune ``self.model`` and return it.

        Args:
            sparsity: target fraction of weights (or channels) removed.
            method: one of ``magnitude``, ``structured_conv``,
                ``structured_mask``, ``lottery_ticket``.
            layer_types: class names of modules to touch.
            scope: ``"layer"`` for a per-tensor threshold (lab default) or
                ``"global"`` for one threshold across all selected weights.
            sparsity_dict: per-parameter sparsity; overrides ``sparsity``.
            exclude: substrings of module names to skip.
            example_input: required by ``structured_conv`` to trace the graph.
        """
        if method not in _METHODS:
            raise ValueError(f"Supported methods: {_METHODS}")
        if method == "lottery_ticket":
            raise NotImplementedError(
                "lottery_ticket is a stub. Implement iterative magnitude "
                "pruning (Frankle & Carbin 2019): prune, rewind weights to "
                "their initialisation, retrain, repeat."
            )

        self.method = method
        self.logger.info("Pruning with method=%s sparsity=%.3f", method, sparsity)
        if self.main_logger:
            self.main_logger.info(f"Applying {method} pruning at sparsity={sparsity}")
        print(f"Pruning model with {method} (sparsity={sparsity})...")

        if method == "magnitude":
            self._prune_unstructured(sparsity, layer_types, scope,
                                     sparsity_dict, exclude)
        elif method == "structured_mask":
            self._prune_structured_mask(sparsity, layer_types, exclude)
        else:  # structured_conv
            self.model = channel_prune(self.model, sparsity,
                                       example_input=example_input)

        print("Pruning completed!")
        return self.model

    def _prune_unstructured(self, sparsity, layer_types, scope,
                            sparsity_dict, exclude) -> None:
        targets = self._target_params(layer_types, exclude)
        if scope == "global" and sparsity_dict is None:
            self._prune_global(targets, sparsity)
            return
        if scope not in ("layer", "global"):
            raise ValueError("scope must be 'layer' or 'global'")
        for name, _module, param in targets:
            rate = (sparsity_dict or {}).get(name, sparsity)
            self.masks[name] = fine_grained_prune(param.detach(), rate)

    @torch.no_grad()
    def _prune_global(self, targets, sparsity: float) -> None:
        """One magnitude threshold across every selected weight."""
        sparsity = min(max(0.0, sparsity), 1.0)
        if sparsity == 0.0:
            for name, _m, param in targets:
                self.masks[name] = torch.ones_like(param, dtype=torch.bool)
            return
        flat = torch.cat([p.detach().abs().flatten() for _n, _m, p in targets])
        num_zeros = round(flat.numel() * sparsity)
        if num_zeros == 0:
            threshold = flat.min() - 1
        else:
            threshold = torch.kthvalue(flat, num_zeros)[0]
        for name, _module, param in targets:
            mask = param.detach().abs() > threshold
            param.detach().mul_(mask)
            self.masks[name] = mask

    @torch.no_grad()
    def _prune_structured_mask(self, sparsity, layer_types, exclude) -> None:
        """Zero whole output channels without resizing. Works on any model."""
        for name, _module, param in self._target_params(layer_types, exclude):
            if param.dim() < 2:
                continue
            importance = param.detach().flatten(1).norm(p=2, dim=1)
            n_prune = int(round(sparsity * importance.numel()))
            if n_prune == 0:
                self.masks[name] = torch.ones_like(param, dtype=torch.bool)
                continue
            drop = torch.argsort(importance)[:n_prune]
            mask = torch.ones_like(param, dtype=torch.bool)
            mask[drop] = False
            param.detach().mul_(mask)
            self.masks[name] = mask

    @torch.no_grad()
    def apply(self, model: Optional[nn.Module] = None) -> None:
        """Re-assert every retained mask. Adapted from MIT 6.5940 Lab 1, cell 47."""
        model = model or self.model
        for name, param in model.named_parameters():
            if name in self.masks:
                param.mul_(self.masks[name])

    def attach(self, model: Optional[nn.Module] = None) -> None:
        """Re-assert masks before every forward pass.

        Use during fine-tuning when you do not control the optimizer loop.
        Adds one multiply per pruned tensor per forward — call ``detach()``
        before benchmarking or exporting.
        """
        model = model or self.model
        self.detach()

        def _reassert(module: nn.Module, _inputs) -> None:
            self.apply(module)

        self._handles.append(model.register_forward_pre_hook(_reassert))

    def detach(self) -> None:
        """Remove hooks registered by ``attach()``."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def summary(self) -> list:
        """Per-layer sparsity report — the before/after demo."""
        rows = []
        for name, param in self.model.named_parameters():
            if name not in self.masks:
                continue
            rows.append({
                "name": name,
                "shape": tuple(param.shape),
                "sparsity": get_sparsity(param),
                "nonzeros": int(param.count_nonzero()),
            })
        return rows

    def export(self, path: str, model: Optional[nn.Module] = None) -> None:
        """Save the pruned model's state dict."""
        model = model or self.model
        if model is None:
            raise ValueError("No pruned model available. Run prune() first.")
        torch.save(model.state_dict(), path)
```

- [ ] **Step 4: Add a temporary `channel_prune` shim so `tinyp.py` imports**

Task 7 replaces this. Append to `tinyp.py`:

```python
def channel_prune(model: nn.Module, prune_ratio, example_input=None) -> nn.Module:
    raise NotImplementedError("structured_conv lands in Task 7")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_pruner.py -v`
Expected: 12 passed

- [ ] **Step 6: Commit**

```bash
git add tinyp.py tests/test_pruner.py
git commit -m "feat: add Pruner facade with magnitude pruning, masks and hooks

Supports layer-scope (lab default) and global-scope thresholds, per-layer
sparsity dicts, structured_mask for arbitrary architectures, and
attach()/apply() for sparsity-aware fine-tuning."
```

---

### Task 6: Execution-order chain resolver

**Files:**
- Modify: `tinyp.py` (append)
- Test: `tests/test_resolver.py`

**Interfaces:**
- Consumes: `tinyp.UnsupportedTopologyError`
- Produces:
  - `_trace_execution_order(model, example_input) -> list[tuple[str, nn.Module]]`
  - `_resolve_conv_chain(model, example_input) -> list[tuple[nn.Conv2d, Optional[nn.BatchNorm2d]]]` in dataflow order

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_resolver.py
import torch
import torch.nn as nn
import pytest

from tinyp import UnsupportedTopologyError, _resolve_conv_chain, _trace_execution_order
from models import build


CIFAR_INPUT = torch.randn(1, 3, 32, 32)


def test_trace_returns_modules_in_dataflow_order():
    model = build("vgg")
    traced = _trace_execution_order(model, CIFAR_INPUT)
    names = [name for name, _m in traced]
    assert names[0] == "backbone.conv0"
    assert names[1] == "backbone.bn0"
    assert names[-1] == "classifier"


def test_resolves_vgg_into_eight_conv_bn_pairs():
    chain = _resolve_conv_chain(build("vgg"), CIFAR_INPUT)
    assert len(chain) == 8
    for conv, bn in chain:
        assert isinstance(conv, nn.Conv2d)
        assert isinstance(bn, nn.BatchNorm2d)
        assert bn.num_features == conv.out_channels


def test_rejects_residual_topology():
    import torchvision
    model = torchvision.models.resnet18(weights=None)
    with pytest.raises(UnsupportedTopologyError, match="residual|branch"):
        _resolve_conv_chain(model, torch.randn(1, 3, 224, 224))


def test_rejects_depthwise_convolutions():
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False), nn.BatchNorm2d(8),
    )
    with pytest.raises(UnsupportedTopologyError, match="grouped|depthwise"):
        _resolve_conv_chain(model, torch.randn(1, 3, 8, 8))


def test_rejects_reused_modules():
    class Reused(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)
        def forward(self, x):
            return self.conv(self.conv(x))

    with pytest.raises(UnsupportedTopologyError, match="more than once"):
        _resolve_conv_chain(Reused(), torch.randn(1, 3, 8, 8))


def test_accepts_convs_without_batchnorm():
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1),
    )
    chain = _resolve_conv_chain(model, torch.randn(1, 3, 8, 8))
    assert len(chain) == 2
    assert chain[0][1] is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_resolver.py -v`
Expected: FAIL — `ImportError: cannot import name '_resolve_conv_chain'`

- [ ] **Step 3: Implement the resolver in `tinyp.py`**

Add `import operator` and `from collections import defaultdict` to the imports, then append:

```python
def _trace_execution_order(model: nn.Module,
                           example_input: torch.Tensor) -> list:
    """Record Conv2d/BatchNorm2d/Linear modules in true dataflow order.

    ``named_modules()`` yields definition order, which does not match execution
    order on non-trivial models. Forward hooks give the real thing.
    """
    order: list = []
    counts: Dict[str, int] = defaultdict(int)
    handles = []

    def make_hook(name: str):
        def hook(module: nn.Module, _inputs, _output) -> None:
            counts[name] += 1
            order.append((name, module))
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            handles.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(example_input)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    reused = [name for name, count in counts.items() if count > 1]
    if reused:
        raise UnsupportedTopologyError(
            f"module(s) {reused} executed more than once (weight sharing or a "
            "loop). Structured pruning cannot resize a shared module safely. "
            "Use method='structured_mask' or method='magnitude'."
        )
    return order


_BRANCHING_TARGETS = (
    operator.add, operator.iadd, torch.add, torch.cat, operator.mul, torch.mul,
)


def _detect_branching(model: nn.Module) -> Optional[list]:
    """Find tensor-merging ops via torch.fx. Returns None if tracing fails."""
    try:
        graph_module = torch.fx.symbolic_trace(model)
    except Exception:
        return None
    found = []
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target in _BRANCHING_TARGETS:
            found.append(str(node.target))
        elif node.op == "call_method" and node.target in ("add", "add_", "mul", "mul_"):
            found.append(f"Tensor.{node.target}")
    return found


def _resolve_conv_chain(model: nn.Module, example_input: torch.Tensor) -> list:
    """Resolve a model into a linear chain of ``(conv, bn_or_None)`` pairs.

    Generalizes MIT 6.5940 Lab 1 cell 79, which hardcoded ``model.backbone`` as
    a flat ``nn.Sequential``. Raises ``UnsupportedTopologyError`` rather than
    silently corrupting models it cannot handle.
    """
    order = _trace_execution_order(model, example_input)

    branches = _detect_branching(model)
    if branches:
        raise UnsupportedTopologyError(
            f"model contains tensor-merging ops {sorted(set(branches))}, i.e. a "
            "residual or branch. Resizing one path would break the other. "
            "Use method='structured_mask' or method='magnitude'."
        )

    # Pair each conv with an immediately-following BatchNorm, if present.
    chain: list = []
    for index, (_name, module) in enumerate(order):
        if not isinstance(module, nn.Conv2d):
            continue
        bn = None
        if index + 1 < len(order):
            candidate = order[index + 1][1]
            if isinstance(candidate, nn.BatchNorm2d) and \
                    candidate.num_features == module.out_channels:
                bn = candidate
        chain.append((module, bn))

    if len(chain) < 2:
        raise UnsupportedTopologyError(
            f"found {len(chain)} conv layer(s); structured pruning needs at "
            "least two so a resized output has a consumer to match."
        )

    for position, (conv, _bn) in enumerate(chain):
        if conv.groups != 1:
            raise UnsupportedTopologyError(
                f"conv at position {position} is grouped/depthwise "
                f"(groups={conv.groups}). Resizing its channels would also "
                "require changing `groups`. Use method='structured_mask'."
            )

    for position in range(len(chain) - 1):
        prev_conv = chain[position][0]
        next_conv = chain[position + 1][0]
        if prev_conv.out_channels != next_conv.in_channels:
            raise UnsupportedTopologyError(
                f"conv {position} outputs {prev_conv.out_channels} channels but "
                f"conv {position + 1} expects {next_conv.in_channels}; the "
                "layers are not directly adjacent. Use method='structured_mask'."
            )

    if branches is None:
        import warnings
        warnings.warn(
            "torch.fx could not trace this model, so branch detection was "
            "skipped. The conv chain passed structural checks, but verify the "
            "pruned model's outputs before trusting them.",
            RuntimeWarning,
        )
    return chain
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_resolver.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add tinyp.py tests/test_resolver.py
git commit -m "feat: add execution-order conv chain resolver

Replaces the lab's hardcoded nn.Sequential walk. Traces true dataflow
order with forward hooks, uses torch.fx to detect residual merges, and
refuses grouped, branching or reused topologies rather than silently
corrupting them."
```

---

### Task 7: `channel_prune` with real tensor removal

**Files:**
- Modify: `tinyp.py` (replace the Task 5 shim)
- Test: `tests/test_structured.py`

**Interfaces:**
- Consumes: `_resolve_conv_chain`
- Produces:
  - `get_num_channels_to_keep(channels: int, prune_ratio: float) -> int`
  - `get_input_channel_importance(weight: torch.Tensor) -> torch.Tensor`
  - `apply_channel_sorting(model, example_input) -> nn.Module`
  - `channel_prune(model, prune_ratio: float | list, example_input, sort_channels: bool = True) -> nn.Module`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_structured.py
import torch
import torch.nn as nn
import pytest

from tinyp import (
    apply_channel_sorting, channel_prune, get_input_channel_importance,
    get_num_channels_to_keep,
)
from models import build
from utils import get_model_macs, count_macs_fallback

CIFAR_INPUT = torch.randn(1, 3, 32, 32)


def test_channels_to_keep_rounds_like_the_lab():
    assert get_num_channels_to_keep(64, 0.3) == 45
    assert get_num_channels_to_keep(128, 0.3) == 90
    assert get_num_channels_to_keep(512, 0.3) == 358


def test_input_channel_importance_is_frobenius_norm():
    weight = torch.zeros(4, 3, 2, 2)
    weight[:, 1] = 1.0                       # channel 1 is the only nonzero
    importance = get_input_channel_importance(weight)
    assert importance.shape == (3,)
    assert importance[1] > importance[0] == importance[2] == 0


def test_sorting_is_an_exact_equivalence_transform():
    model = build("vgg").eval()
    sorted_model = apply_channel_sorting(model, CIFAR_INPUT).eval()
    with torch.no_grad():
        assert torch.allclose(model(CIFAR_INPUT), sorted_model(CIFAR_INPUT), atol=1e-5)


def test_channel_prune_shrinks_tensors_and_module_attributes():
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT)
    conv0 = pruned.backbone.conv0
    assert conv0.weight.shape[0] == 45
    assert conv0.out_channels == 45           # lab leaves this stale; TinyP fixes it
    assert pruned.backbone.bn0.num_features == 45
    assert pruned.backbone.conv1.in_channels == 45


def test_channel_prune_leaves_last_conv_output_intact():
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT)
    assert pruned.backbone.conv7.out_channels == 512
    assert pruned.classifier.in_features == 512


def test_pruned_model_still_runs_and_keeps_output_shape():
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT).eval()
    with torch.no_grad():
        assert pruned(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_original_model_is_not_mutated():
    model = build("vgg")
    channel_prune(model, 0.3, example_input=CIFAR_INPUT)
    assert model.backbone.conv0.weight.shape[0] == 64


def test_fallback_mac_count_matches_analytic_values():
    """Conv+Linear-only MACs, derived analytically from the VGG architecture."""
    model = build("vgg")
    assert count_macs_fallback(model, CIFAR_INPUT) == 605_754_368
    pruned = channel_prune(model, 0.3, example_input=CIFAR_INPUT)
    assert count_macs_fallback(pruned, CIFAR_INPUT) == 305_097_920


@pytest.mark.skipif(
    pytest.importorskip("torchprofile", reason="torchprofile not installed") is None,
    reason="torchprofile not installed",
)
def test_channel_prune_macs_equals_lab_golden():
    """Golden value asserted in MIT 6.5940 Lab 1, cell 81.

    Only reproducible with torchprofile, which traces BatchNorm and reduction
    ops at ATen level; the fallback counter sees conv/linear only.
    """
    pruned = channel_prune(build("vgg"), 0.3, example_input=CIFAR_INPUT)
    assert get_model_macs(pruned, CIFAR_INPUT) == 305_388_064


def test_per_layer_ratios_are_accepted():
    ratios = [0.5] + [0.3] * 6
    pruned = channel_prune(build("vgg"), ratios, example_input=CIFAR_INPUT)
    assert pruned.backbone.conv0.out_channels == 32
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_structured.py -v`
Expected: FAIL — `ImportError: cannot import name 'apply_channel_sorting'`

- [ ] **Step 3: Replace the Task 5 shim with the real implementation**

Add `import copy` to the imports. Delete the shim and append:

```python
def get_num_channels_to_keep(channels: int, prune_ratio: float) -> int:
    """Channels to preserve. Adapted from MIT 6.5940 Lab 1, cell 79."""
    return int(round((1 - prune_ratio) * channels))


def get_input_channel_importance(weight: torch.Tensor) -> torch.Tensor:
    """Frobenius norm per input channel. Adapted from MIT 6.5940 Lab 1, cell 86."""
    importances = []
    for i_c in range(weight.shape[1]):
        channel_weight = weight.detach()[:, i_c]
        importances.append(torch.norm(channel_weight, p=2).view(1))
    return torch.cat(importances)


@torch.no_grad()
def apply_channel_sorting(model: nn.Module,
                          example_input: torch.Tensor) -> nn.Module:
    """Reorder channels most- to least-important, preserving model outputs.

    Adapted from MIT 6.5940 Lab 1, cell 86, generalized to any resolvable chain.
    Permuting a conv's output channels, its BatchNorm's four tensors and the
    next conv's input channels together is an exact equivalence transform.
    """
    model = copy.deepcopy(model)
    chain = _resolve_conv_chain(model, example_input)

    for i_conv in range(len(chain) - 1):
        prev_conv, prev_bn = chain[i_conv]
        next_conv, _next_bn = chain[i_conv + 1]

        importance = get_input_channel_importance(next_conv.weight)
        sort_idx = torch.argsort(importance, descending=True)

        prev_conv.weight.copy_(
            torch.index_select(prev_conv.weight.detach(), 0, sort_idx))
        if prev_conv.bias is not None:
            prev_conv.bias.copy_(
                torch.index_select(prev_conv.bias.detach(), 0, sort_idx))
        if prev_bn is not None:
            for tensor_name in ("weight", "bias", "running_mean", "running_var"):
                tensor = getattr(prev_bn, tensor_name)
                tensor.copy_(torch.index_select(tensor.detach(), 0, sort_idx))
        next_conv.weight.copy_(
            torch.index_select(next_conv.weight.detach(), 1, sort_idx))

    return model


@torch.no_grad()
def channel_prune(model: nn.Module, prune_ratio, example_input: torch.Tensor,
                  sort_channels: bool = True) -> nn.Module:
    """Remove output channels from every conv in the model's chain.

    Adapted from MIT 6.5940 Lab 1, cell 79. Unlike the lab, this resolves the
    conv chain from execution order rather than assuming ``model.backbone``,
    and updates ``out_channels`` / ``in_channels`` / ``num_features`` so
    ``print(model)`` reflects the new shapes.

    Args:
        model: source model; deep-copied, never mutated.
        prune_ratio: uniform float, or a list of length ``n_convs - 1``.
        example_input: one sample used to trace the graph.
        sort_channels: rank channels by importance before keeping the first k.
    """
    if example_input is None:
        raise ValueError("structured_conv needs example_input to trace the graph")

    if sort_channels:
        model = apply_channel_sorting(model, example_input)
    else:
        model = copy.deepcopy(model)

    chain = _resolve_conv_chain(model, example_input)
    n_conv = len(chain)

    if isinstance(prune_ratio, (list, tuple)):
        if len(prune_ratio) != n_conv - 1:
            raise ValueError(
                f"expected {n_conv - 1} ratios for {n_conv} convs, "
                f"got {len(prune_ratio)}"
            )
        ratios = list(prune_ratio)
    elif isinstance(prune_ratio, float):
        ratios = [prune_ratio] * (n_conv - 1)
    else:
        raise TypeError("prune_ratio must be a float or a list of floats")

    # The final conv's output is left intact — resizing it would require
    # resizing the classifier too. The lab makes the same choice.
    for i_ratio, p_ratio in enumerate(ratios):
        prev_conv, prev_bn = chain[i_ratio]
        next_conv, _ = chain[i_ratio + 1]
        n_keep = get_num_channels_to_keep(prev_conv.out_channels, p_ratio)

        prev_conv.weight.set_(prev_conv.weight.detach()[:n_keep])
        if prev_conv.bias is not None:
            prev_conv.bias.set_(prev_conv.bias.detach()[:n_keep])
        prev_conv.out_channels = n_keep

        if prev_bn is not None:
            prev_bn.weight.set_(prev_bn.weight.detach()[:n_keep])
            prev_bn.bias.set_(prev_bn.bias.detach()[:n_keep])
            prev_bn.running_mean.set_(prev_bn.running_mean.detach()[:n_keep])
            prev_bn.running_var.set_(prev_bn.running_var.detach()[:n_keep])
            prev_bn.num_features = n_keep

        next_conv.weight.set_(next_conv.weight.detach()[:, :n_keep])
        next_conv.in_channels = n_keep

    return model
```

Also extend `__all__`:

```python
__all__ = [
    "Pruner", "fine_grained_prune", "channel_prune", "apply_channel_sorting",
    "get_input_channel_importance", "get_num_channels_to_keep",
    "UnsupportedTopologyError",
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_structured.py -v`
Expected: 10 passed. If `test_channel_prune_macs_equals_lab_golden` fails, the generalization diverged from the notebook — fix the code, not the constant.

- [ ] **Step 5: Run the whole suite**

Run: `.venv/bin/pytest -v`
Expected: all green (Tasks 2–7).

- [ ] **Step 6: Commit**

```bash
git add tinyp.py tests/test_structured.py
git commit -m "feat: add structured channel pruning with real tensor removal

Physically resizes conv/BN/next-conv tensors and updates module
attributes so print(model) reflects the new shapes — the lab leaves them
stale. Reproduces the lab's golden MAC count of 305,388,064 at ratio 0.3."
```

---

### Task 8: Sensitivity scan

**Files:**
- Modify: `tinyp.py` (append a method to `Pruner`)
- Test: `tests/test_sensitivity.py`

**Interfaces:**
- Consumes: `fine_grained_prune`
- Produces: `Pruner.sensitivity_scan(eval_fn, scan_start=0.4, scan_end=1.0, step=0.1, layer_types=("Conv2d","Linear"), verbose=True) -> tuple[list[float], dict[str, list[float]]]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_sensitivity.py
import torch
import torch.nn as nn

from tinyp import Pruner


def _model():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Flatten(), nn.Linear(4 * 4 * 4, 2))


def test_scan_returns_a_curve_per_layer():
    model = _model()
    pruner = Pruner(model)
    sparsities, curves = pruner.sensitivity_scan(
        eval_fn=lambda m: 100.0, scan_start=0.4, scan_end=0.8, step=0.2, verbose=False)
    assert len(sparsities) == 2
    assert set(curves) == {"0.weight", "2.weight"}
    assert all(len(v) == 2 for v in curves.values())


def test_scan_restores_weights_afterwards():
    model = _model()
    before = model[0].weight.detach().clone()
    Pruner(model).sensitivity_scan(eval_fn=lambda m: 0.0, scan_start=0.5,
                                   scan_end=0.9, step=0.2, verbose=False)
    assert torch.equal(model[0].weight, before)


def test_scan_records_the_accuracy_the_eval_fn_returns():
    calls = []

    def fake_eval(model):
        calls.append(1)
        return float(len(calls))

    _, curves = Pruner(_model()).sensitivity_scan(
        eval_fn=fake_eval, scan_start=0.5, scan_end=0.7, step=0.1, verbose=False)
    assert curves["0.weight"] == [1.0, 2.0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_sensitivity.py -v`
Expected: FAIL — `AttributeError: 'Pruner' object has no attribute 'sensitivity_scan'`

- [ ] **Step 3: Add `sensitivity_scan` to the `Pruner` class**

```python
    @torch.no_grad()
    def sensitivity_scan(self, eval_fn, scan_start: float = 0.4,
                         scan_end: float = 1.0, step: float = 0.1,
                         layer_types: Sequence[str] = ("Conv2d", "Linear"),
                         exclude: Optional[Sequence[str]] = None,
                         verbose: bool = True) -> Tuple[list, Dict[str, list]]:
        """Measure each layer's accuracy sensitivity to increasing sparsity.

        Adapted from MIT 6.5940 Lab 1, cell 52. Prunes one layer at a time,
        evaluates, then restores that layer before moving on. The result feeds
        ``prune(sparsity_dict=...)``.

        Args:
            eval_fn: callable taking the model and returning an accuracy float.

        Returns:
            ``(sparsities, {param_name: [accuracy per sparsity]})``
        """
        sparsities = []
        value = scan_start
        while value < scan_end - 1e-9:
            sparsities.append(round(value, 4))
            value += step

        curves: Dict[str, list] = {}
        targets = self._target_params(layer_types, exclude)
        for index, (name, _module, param) in enumerate(targets):
            original = param.detach().clone()
            accuracies = []
            for sparsity in sparsities:
                fine_grained_prune(param.detach(), sparsity=sparsity)
                accuracy = float(eval_fn(self.model))
                accuracies.append(accuracy)
                if verbose:
                    print(f"  [{index + 1}/{len(targets)}] {name} "
                          f"sparsity={sparsity:.2f}: accuracy={accuracy:.2f}%")
                param.detach().copy_(original)
            curves[name] = accuracies
        return sparsities, curves
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_sensitivity.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add tinyp.py tests/test_sensitivity.py
git commit -m "feat: add per-layer sensitivity scan"
```

---

### Task 9: `train.py` — sparsity-aware fine-tuning

**Files:**
- Create: `train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `Pruner.apply`
- Produces:
  - `evaluate(model, dataloader, device=None, verbose=True) -> float`
  - `train_one_epoch(model, dataloader, criterion, optimizer, scheduler, device=None, callbacks=None) -> None`
  - `finetune(model, dataloader, epochs=5, lr=0.01, pruner=None, device=None, test_loader=None) -> tuple[nn.Module, float]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

from train import evaluate, finetune
from tinyp import Pruner
from utils import get_sparsity


def _loader(n=16):
    x = torch.randn(n, 3, 4, 4)
    y = torch.randint(0, 2, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=8)


def _model():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Flatten(), nn.Linear(4 * 4 * 4, 2))


def test_evaluate_returns_a_percentage():
    accuracy = evaluate(_model(), _loader(), device="cpu", verbose=False)
    assert 0.0 <= accuracy <= 100.0


def test_finetune_preserves_sparsity_when_given_a_pruner():
    model = _model()
    pruner = Pruner(model)
    pruner.prune(sparsity=0.5, method="magnitude")
    finetune(model, _loader(), epochs=2, lr=0.1, pruner=pruner,
             device="cpu", test_loader=_loader())
    assert get_sparsity(model[0].weight) == pytest.approx(0.5, abs=0.02)


def test_finetune_without_a_pruner_lets_weights_move():
    model = _model()
    Pruner(model).prune(sparsity=0.5, method="magnitude")
    finetune(model, _loader(), epochs=2, lr=0.5, device="cpu", test_loader=_loader())
    assert get_sparsity(model[0].weight) < 0.5


def test_finetune_returns_model_and_best_accuracy():
    model, best = finetune(_model(), _loader(), epochs=1, device="cpu",
                           test_loader=_loader())
    assert isinstance(model, nn.Module)
    assert 0.0 <= best <= 100.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_train.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'train'`

- [ ] **Step 3: Implement `train.py`**

```python
"""Sparsity-aware training helpers for TinyP.

Adapted from MIT 6.5940 Lab 1, cells 13, 14 and 72. Device-agnostic: the lab
hardcodes ``.cuda()``.
"""
import copy
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def _resolve_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def evaluate(model: nn.Module, dataloader: DataLoader,
             device: Optional[str] = None, verbose: bool = True) -> float:
    """Top-1 accuracy in percent. Adapted from MIT 6.5940 Lab 1, cell 14."""
    device = _resolve_device(device)
    model.to(device).eval()

    num_samples, num_correct = 0, 0
    for inputs, targets in tqdm(dataloader, desc="eval", leave=False,
                                disable=not verbose):
        inputs, targets = inputs.to(device), targets.to(device)
        predictions = model(inputs).argmax(dim=1)
        num_samples += targets.size(0)
        num_correct += (predictions == targets).sum().item()

    return num_correct / num_samples * 100


def train_one_epoch(model: nn.Module, dataloader: DataLoader,
                    criterion: nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler, device: Optional[str] = None,
                    callbacks: Optional[Sequence[Callable[[], None]]] = None) -> None:
    """One training pass. Adapted from MIT 6.5940 Lab 1, cell 13.

    ``callbacks`` run after every optimizer step — this is where the pruning
    mask gets re-asserted so gradients cannot resurrect pruned weights.
    """
    device = _resolve_device(device)
    model.to(device).train()

    for inputs, targets in tqdm(dataloader, desc="train", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        for callback in (callbacks or ()):
            callback()


def finetune(model: nn.Module, dataloader: DataLoader, epochs: int = 5,
             lr: float = 0.01, pruner=None, device: Optional[str] = None,
             test_loader: Optional[DataLoader] = None,
             momentum: float = 0.9, weight_decay: float = 1e-4
             ) -> Tuple[nn.Module, float]:
    """Recover accuracy after pruning, keeping the model sparse throughout.

    Adapted from MIT 6.5940 Lab 1, cell 72. Loads the best checkpoint back into
    ``model`` before returning.

    Args:
        pruner: if given, its masks are re-asserted after every optimizer step.
        test_loader: evaluated each epoch; falls back to ``dataloader``.

    Returns:
        ``(model, best_accuracy)``
    """
    device = _resolve_device(device)
    test_loader = test_loader or dataloader

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                                weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss()

    callbacks = [lambda: pruner.apply(model)] if pruner is not None else None

    best_accuracy = 0.0
    best_checkpoint = copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        train_one_epoch(model, dataloader, criterion, optimizer, scheduler,
                        device=device, callbacks=callbacks)
        accuracy = evaluate(model, test_loader, device=device, verbose=False)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_checkpoint = copy.deepcopy(model.state_dict())
        print(f"    Epoch {epoch + 1} Accuracy {accuracy:.2f}% / "
              f"Best {best_accuracy:.2f}%")

    model.load_state_dict(best_checkpoint)
    return model, best_accuracy
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_train.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_train.py
git commit -m "feat: add sparsity-aware fine-tuning

Masks are re-asserted after every optimizer step via callbacks, so
gradient updates cannot resurrect pruned weights."
```

---

### Task 10: Model loading and inference helpers

**Files:**
- Modify: `utils.py` (append)
- Test: `tests/test_loading.py`

**Interfaces:**
- Consumes: `models.build`
- Produces:
  - `load_model(model_path, arch=None, device="cpu", torch_dtype=torch.float32) -> tuple[nn.Module, Any]` — the second element is a tokenizer/processor, or `None` for vision models
  - `get_classification(model, inputs, topk=1, device=None) -> list[list[int]]`
  - `get_generation(model, modality, input_data, tokenizer=None, processor=None, device=None, max_new_tokens=20) -> str`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_loading.py
import torch
import pytest

from utils import load_model, get_classification
from models import build


def test_loads_registered_arch_with_checkpoint(tmp_path):
    reference = build("vgg")
    checkpoint = tmp_path / "vgg.pth"
    torch.save({"state_dict": reference.state_dict()}, checkpoint)

    model, aux = load_model(str(checkpoint), arch="vgg")
    assert aux is None
    assert torch.equal(model.backbone.conv0.weight, reference.backbone.conv0.weight)


def test_loads_bare_state_dict_without_wrapper_key(tmp_path):
    reference = build("vgg")
    checkpoint = tmp_path / "bare.pth"
    torch.save(reference.state_dict(), checkpoint)
    model, _ = load_model(str(checkpoint), arch="vgg")
    assert torch.equal(model.classifier.weight, reference.classifier.weight)


def test_arch_without_checkpoint_returns_random_weights():
    model, _ = load_model(None, arch="vgg")
    assert model.backbone.conv0.weight.shape == (64, 3, 3, 3)


def test_missing_checkpoint_raises_with_a_download_hint():
    with pytest.raises(FileNotFoundError, match="fetch_assets"):
        load_model("./models/does-not-exist.pth", arch="vgg")


def test_get_classification_returns_topk_indices():
    model = build("vgg")
    preds = get_classification(model, torch.randn(2, 3, 32, 32), topk=3)
    assert len(preds) == 2
    assert all(len(p) == 3 for p in preds)
    assert all(0 <= i < 10 for p in preds for i in p)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_loading.py -v`
Expected: FAIL — `ImportError: cannot import name 'load_model'`

- [ ] **Step 3: Append to `utils.py`**

```python
def load_model(model_path: Optional[str], arch: Optional[str] = None,
               device: str = "cpu", torch_dtype=torch.float32):
    """Load a model offline, from a registered arch or a Hugging Face directory.

    Args:
        model_path: checkpoint file, HF model directory, or ``None`` to build
            ``arch`` with random weights.
        arch: key in ``models.ARCH_REGISTRY``. Required for checkpoint files.

    Returns:
        ``(model, aux)`` where ``aux`` is a tokenizer/processor for Hugging Face
        models and ``None`` for registered architectures.
    """
    if arch is not None:
        from models import build
        model = build(arch)
        if model_path is not None:
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Checkpoint not found at {model_path}. Download it first:\n"
                    f"  python scripts/fetch_assets.py --{arch}"
                )
            # weights_only=True: the checkpoint is a dict of tensors, and the
            # permissive unpickler would execute arbitrary code from a
            # tampered file.
            checkpoint = torch.load(model_path, map_location="cpu",
                                    weights_only=True)
            state_dict = checkpoint.get("state_dict", checkpoint) \
                if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state_dict)
        return model.to(device).to(torch_dtype), None

    if model_path is None:
        raise ValueError("provide either arch= or model_path=")

    if not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Download it first:\n"
            f"  python scripts/fetch_assets.py --help"
        )

    # Hugging Face directory — offline only, never hits the network.
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    loader = AutoModelForCausalLM if getattr(config, "is_decoder", False) \
        or "CausalLM" in str(getattr(config, "architectures", "")) else AutoModel
    model = loader.from_pretrained(model_path, local_files_only=True,
                                   torch_dtype=torch_dtype)
    try:
        aux = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    except Exception:
        aux = None
    return model.to(device), aux


@torch.inference_mode()
def get_classification(model: nn.Module, inputs: torch.Tensor, topk: int = 1,
                       device: Optional[str] = None) -> list:
    """Top-k class indices per sample — the vision counterpart of get_generation."""
    device = torch.device(device) if device else next(model.parameters()).device
    model.to(device).eval()
    logits = model(inputs.to(device))
    return logits.topk(topk, dim=1).indices.tolist()


@torch.inference_mode()
def get_generation(model: nn.Module, modality: str, input_data,
                   tokenizer=None, processor=None, device: Optional[str] = None,
                   max_new_tokens: int = 20) -> str:
    """Post-pruning inference smoke test. Mirrors TinyQ's get_generation."""
    device = torch.device(device) if device else next(model.parameters()).device
    model.to(device).eval()

    if modality == "text":
        if tokenizer is None:
            raise ValueError("Tokenizer must be provided for text modality")
        inputs = tokenizer(input_data, return_tensors="pt").to(device)
        pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 pad_token_id=pad_token_id)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    if modality in ("audio", "image", "video"):
        if processor is None:
            raise ValueError(f"Processor must be provided for {modality} modality")
        extra = {"sampling_rate": 16000} if modality == "audio" else {}
        inputs = processor(input_data, return_tensors="pt", **extra).to(device)
        outputs = model.generate(**inputs)
        return processor.decode(outputs[0], skip_special_tokens=True)

    raise ValueError(f"Unsupported modality: {modality}. "
                     "Available: text, audio, image, video")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_loading.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add utils.py tests/test_loading.py
git commit -m "feat: add offline model loading and inference helpers"
```

---

### Task 11: Asset fetcher

**Files:**
- Create: `scripts/fetch_assets.py`
- Test: manual (this is the only network-touching code)

**Interfaces:**
- Consumes: nothing
- Produces: `models/vgg-cifar10/vgg.cifar.pretrained.pth`, `data/cifar10/`

- [ ] **Step 1: Implement `scripts/fetch_assets.py`**

```python
"""One-time asset download for TinyP.

This is the only module in the repository that performs network I/O. Nothing
reachable from `import tinyp` touches the network.

Usage:
    python scripts/fetch_assets.py --vgg --cifar10
"""
import argparse
import os
import sys
from urllib.request import urlretrieve

VGG_CIFAR10_URL = "https://hanlab18.mit.edu/files/course/labs/vgg.cifar.pretrained.pth"
VGG_DIR = "models/vgg-cifar10"
CIFAR10_DIR = "data/cifar10"


def download_url(url: str, model_dir: str = ".", overwrite: bool = False) -> str:
    """Adapted from MIT 6.5940 Lab 1, cell 11.

    The lab sets ``ssl._create_default_https_context = _create_unverified_context``
    to work around Colab. That globally disables TLS verification and exposes
    every subsequent HTTPS call in the process to MITM, so it is deliberately
    NOT carried over — the host serves a valid certificate with HSTS.
    """
    target = os.path.join(os.path.expanduser(model_dir), url.split("/")[-1])
    os.makedirs(model_dir, exist_ok=True)
    if not os.path.exists(target) or overwrite:
        sys.stderr.write(f'Downloading "{url}" to {target}\n')
        urlretrieve(url, target)
    else:
        print(f"Already present: {target}")
    return target


def fetch_vgg(overwrite: bool = False) -> str:
    path = download_url(VGG_CIFAR10_URL, VGG_DIR, overwrite)
    print(f"VGG-CIFAR10 checkpoint: {path}")
    return path


def fetch_cifar10() -> str:
    from torchvision.datasets import CIFAR10
    for train in (True, False):
        CIFAR10(root=CIFAR10_DIR, train=train, download=True)
    print(f"CIFAR-10: {CIFAR10_DIR}")
    return CIFAR10_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TinyP assets")
    parser.add_argument("--vgg", action="store_true",
                        help="MIT 6.5940 pretrained VGG-CIFAR10 checkpoint")
    parser.add_argument("--cifar10", action="store_true", help="CIFAR-10 dataset")
    parser.add_argument("--all", action="store_true", help="everything")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (args.vgg or args.cifar10 or args.all):
        parser.error("choose at least one of --vgg, --cifar10, --all")
    if args.vgg or args.all:
        fetch_vgg(args.overwrite)
    if args.cifar10 or args.all:
        fetch_cifar10()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run: `.venv/bin/python scripts/fetch_assets.py --all`
Expected: `models/vgg-cifar10/vgg.cifar.pretrained.pth` (~35 MB) and `data/cifar10/` (~170 MB) exist.

- [ ] **Step 3: Verify the checkpoint loads into the reference architecture**

Run:
```bash
.venv/bin/python -c "
from utils import load_model, get_num_parameters
m, _ = load_model('models/vgg-cifar10/vgg.cifar.pretrained.pth', arch='vgg')
print('params:', get_num_parameters(m))
"
```
Expected: `params: 9228362`. A `RuntimeError` about unexpected keys means `models/vgg.py` drifted from the lab.

- [ ] **Step 4: Confirm offline-first holds**

Run: `.venv/bin/python -c "import tinyp, bench, utils, train; print('no network imports')"`
Expected: prints the message. Confirm by inspection that no module other than `scripts/fetch_assets.py` imports `urllib`, `requests`, or calls `download=True`.

- [ ] **Step 5: Commit**

```bash
git add scripts/fetch_assets.py
git commit -m "feat: add one-time asset fetcher for VGG checkpoint and CIFAR-10

The only module in the repo that performs network I/O."
```

---

### Task 12: `bench.py`

**Files:**
- Create: `bench.py`
- Test: `tests/test_bench.py`

**Interfaces:**
- Consumes: all of `utils`, `tinyp.Pruner`, `train.evaluate`
- Produces:
  - `profile_model(model, dummy_input, device="cpu", eval_fn=None) -> dict` with keys `sparsity`, `params`, `size_dense_mib`, `size_nonzero_mib`, `macs`, `latency_ms`, `accuracy`
  - `compare(original_stats: dict, pruned_stats: dict) -> str` — the formatted table

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench.py
import torch
import torch.nn as nn

from bench import profile_model, compare


def _model():
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Flatten(), nn.Linear(8 * 4 * 4, 10))


def test_profile_reports_every_metric():
    stats = profile_model(_model(), torch.randn(1, 3, 4, 4), device="cpu")
    assert set(stats) >= {"sparsity", "params", "size_dense_mib",
                          "size_nonzero_mib", "macs", "latency_ms"}
    assert stats["params"] > 0 and stats["macs"] > 0 and stats["latency_ms"] > 0


def test_nonzero_size_drops_after_masking_but_dense_size_does_not():
    model = _model()
    dummy = torch.randn(1, 3, 4, 4)
    before = profile_model(model, dummy, device="cpu")
    with torch.no_grad():
        model[0].weight.zero_()
    after = profile_model(model, dummy, device="cpu")
    assert after["size_dense_mib"] == before["size_dense_mib"]
    assert after["size_nonzero_mib"] < before["size_nonzero_mib"]
    assert after["macs"] == before["macs"]        # masking never reduces MACs


def test_compare_renders_a_table_with_both_size_rows():
    dummy = torch.randn(1, 3, 4, 4)
    stats = profile_model(_model(), dummy, device="cpu")
    table = compare(stats, stats)
    assert "Size (dense)" in table and "Size (nonzero)" in table
    assert "Original" in table and "Pruned" in table
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_bench.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bench'`

- [ ] **Step 3: Implement `bench.py`**

```python
"""Benchmark a model before and after pruning.

Reports two size metrics because TinyP's two pruning families compress
differently: unstructured pruning shrinks only the nonzero count, while
structured pruning shrinks the tensors themselves.
"""
import argparse
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn

from utils import (MiB, get_model_macs, get_model_size, get_model_sparsity,
                   get_num_parameters, load_model, measure_latency, setup_logging)


def profile_model(model: nn.Module, dummy_input: torch.Tensor,
                  device: str = "cpu",
                  eval_fn: Optional[Callable[[nn.Module], float]] = None,
                  n_warmup: int = 20, n_test: int = 100) -> Dict[str, float]:
    """Measure sparsity, size, MACs and latency for one model."""
    model = model.to(device).eval()
    dummy_input = dummy_input.to(device)
    return {
        "sparsity": get_model_sparsity(model),
        "params": get_num_parameters(model),
        "size_dense_mib": get_model_size(model, count_nonzero_only=False) / MiB,
        "size_nonzero_mib": get_model_size(model, count_nonzero_only=True) / MiB,
        "macs": get_model_macs(model, dummy_input),
        "latency_ms": measure_latency(model, dummy_input, n_warmup, n_test) * 1000,
        "accuracy": eval_fn(model) if eval_fn else None,
    }


_ROWS = [
    ("Sparsity",       "sparsity",         lambda v: f"{v * 100:.2f}%",  False),
    ("Params",         "params",           lambda v: f"{v / 1e6:.2f} M", True),
    ("Size (dense)",   "size_dense_mib",   lambda v: f"{v:.2f} MiB",     True),
    ("Size (nonzero)", "size_nonzero_mib", lambda v: f"{v:.2f} MiB",     True),
    ("MACs",           "macs",             lambda v: f"{v / 1e6:.0f} M", True),
    ("Latency",        "latency_ms",       lambda v: f"{v:.2f} ms",      True),
    ("Accuracy",       "accuracy",         lambda v: f"{v:.2f}%",        False),
]


def compare(original: Dict[str, float], pruned: Dict[str, float]) -> str:
    """Render the original-vs-pruned comparison table."""
    template = "{:<16} {:<16} {:<16} {:<16}"
    lines = [template.format("", "Original", "Pruned", "Reduction")]
    lines.append("-" * 64)
    for label, key, fmt, show_ratio in _ROWS:
        before, after = original.get(key), pruned.get(key)
        if before is None and after is None:
            continue
        ratio = "-"
        if show_ratio and before and after:
            ratio = f"{before / after:.2f}x"
        lines.append(template.format(
            label,
            fmt(before) if before is not None else "-",
            fmt(after) if after is not None else "-",
            ratio,
        ))
    return "\n".join(lines)


def main(args) -> None:
    from tinyp import Pruner

    logger = setup_logging("benchmark", args.log_dir)
    logger.info("Benchmark: model=%s method=%s sparsity=%.2f",
                args.model_path, args.method, args.sparsity)

    model, _ = load_model(args.model_path, arch=args.arch)
    dummy_input = torch.randn(1, *[int(d) for d in args.input_shape.split(",")])

    eval_fn = None
    if args.eval:
        from torch.utils.data import DataLoader
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import ToTensor
        from train import evaluate
        test_set = CIFAR10(root=args.data_dir, train=False, download=False,
                           transform=ToTensor())
        loader = DataLoader(test_set, batch_size=256, num_workers=2)
        eval_device = "cuda" if torch.cuda.is_available() else "cpu"
        eval_fn = lambda m: evaluate(m, loader, device=eval_device, verbose=False)

    print("\nProfiling original model...")
    original_stats = profile_model(model, dummy_input, args.device, eval_fn)

    print(f"Pruning with {args.method} at sparsity={args.sparsity}...")
    import copy
    pruner = Pruner(copy.deepcopy(model))
    pruned = pruner.prune(sparsity=args.sparsity, method=args.method,
                          example_input=dummy_input)

    print("Profiling pruned model...")
    pruned_stats = profile_model(pruned, dummy_input, args.device, eval_fn)

    table = compare(original_stats, pruned_stats)
    print(f"\n{table}\n")
    logger.info("\n%s", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark original vs pruned models")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a local checkpoint")
    parser.add_argument("--arch", type=str, default="vgg",
                        help="Registered architecture name")
    parser.add_argument("--method", type=str, default="magnitude",
                        choices=["magnitude", "structured_conv", "structured_mask"])
    parser.add_argument("--sparsity", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for latency measurement (cpu simulates edge)")
    parser.add_argument("--input_shape", type=str, default="3,32,32")
    parser.add_argument("--eval", action="store_true",
                        help="Also measure CIFAR-10 top-1 accuracy")
    parser.add_argument("--data_dir", type=str, default="data/cifar10")
    parser.add_argument("--log_dir", type=str, default="logs")
    main(parser.parse_args())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_bench.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add bench.py tests/test_bench.py
git commit -m "feat: add benchmark comparing original vs pruned models

Reports dense and nonzero-counted size separately, so unstructured
pruning's compression shows up without overstating its speed benefit."
```

---

### Task 13: `examples.py` CLI

**Files:**
- Create: `examples.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `utils.load_model`, `tinyp.Pruner`, `train.finetune`, `train.evaluate`
- Produces: `build_parser() -> argparse.ArgumentParser`, `main(args) -> None`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_cli.py
import pytest

from examples import build_parser


def test_parser_exposes_the_documented_flags():
    args = build_parser().parse_args([
        "--model_path", "./models/vgg-cifar10/vgg.cifar.pretrained.pth",
        "--arch", "vgg", "--sparsity", "0.9", "--method", "magnitude",
        "--test_inference", "--pruned_path", "./pruned_model",
    ])
    assert args.sparsity == 0.9
    assert args.method == "magnitude"
    assert args.test_inference is True
    assert args.pruned_path == "./pruned_model"


def test_parser_defaults_match_the_readme():
    args = build_parser().parse_args([])
    assert args.sparsity == 0.9
    assert args.method == "magnitude"
    assert args.arch == "vgg"
    assert args.finetune_epochs == 0


def test_parser_rejects_unknown_method():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--method", "nonsense"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'examples'`

- [ ] **Step 3: Implement `examples.py`**

```python
"""TinyP CLI — prune a local model, optionally fine-tune, and export it.

    python examples.py \
        --model_path ./models/vgg-cifar10/vgg.cifar.pretrained.pth \
        --arch vgg --sparsity 0.9 --method magnitude \
        --test_inference --pruned_path ./pruned_model.pth
"""
import argparse

import torch

from tinyp import Pruner
from utils import (MiB, get_classification, get_model_size, get_model_sparsity,
                   load_model, setup_logging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prune PyTorch models")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a local checkpoint or HF model directory")
    parser.add_argument("--arch", type=str, default="vgg",
                        help="Registered architecture name")
    parser.add_argument("--sparsity", type=float, default=0.9,
                        help="Target sparsity, e.g. 0.9 prunes 90%%")
    parser.add_argument("--method", type=str, default="magnitude",
                        choices=["magnitude", "structured_conv",
                                 "structured_mask", "lottery_ticket"])
    parser.add_argument("--scope", type=str, default="layer",
                        choices=["layer", "global"])
    parser.add_argument("--input_shape", type=str, default="3,32,32")
    parser.add_argument("--finetune_epochs", type=int, default=0,
                        help="Epochs of sparsity-aware fine-tuning (0 = skip)")
    parser.add_argument("--data_dir", type=str, default="data/cifar10")
    parser.add_argument("--test_inference", action="store_true",
                        help="Run an inference smoke test after pruning")
    parser.add_argument("--pruned_path", type=str, default="./pruned_model.pth")
    return parser


def _cifar10_loaders(data_dir: str):
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import (Compose, RandomCrop,
                                        RandomHorizontalFlip, ToTensor)
    transforms = {
        "train": Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(), ToTensor()]),
        "test": ToTensor(),
    }
    loaders = {}
    for split in ("train", "test"):
        dataset = CIFAR10(root=data_dir, train=(split == "train"),
                          download=False, transform=transforms[split])
        loaders[split] = DataLoader(dataset, batch_size=256,
                                    shuffle=(split == "train"), num_workers=2)
    return loaders


def main(args) -> None:
    logger = setup_logging("tinyp", "logs")
    logger.info("TinyP session started")

    try:
        logger.info(f"Loading model from {args.model_path}")
        model, _aux = load_model(args.model_path, arch=args.arch)
        dummy_input = torch.randn(1, *[int(d) for d in args.input_shape.split(",")])

        print("\n" + "=" * 60)
        print("ORIGINAL MODEL ARCHITECTURE")
        print("=" * 60)
        print(model)
        print(f"\nSize: {get_model_size(model) / MiB:.2f} MiB | "
              f"Sparsity: {get_model_sparsity(model) * 100:.2f}%")

        pruner = Pruner(model, logger=logger)
        pruned = pruner.prune(sparsity=args.sparsity, method=args.method,
                              scope=args.scope, example_input=dummy_input)

        print("\n" + "=" * 60)
        print(f"PRUNED MODEL ARCHITECTURE ({args.method} @ {args.sparsity})")
        print("=" * 60)
        print(pruned)
        print(f"\nSize (dense):   {get_model_size(pruned) / MiB:.2f} MiB")
        print(f"Size (nonzero): "
              f"{get_model_size(pruned, count_nonzero_only=True) / MiB:.2f} MiB")
        print(f"Sparsity:       {get_model_sparsity(pruned) * 100:.2f}%")

        rows = pruner.summary()
        if rows:
            print(f"\n{'Layer':<28}{'Shape':<22}{'Sparsity':>10}")
            print("-" * 60)
            for row in rows:
                print(f"{row['name']:<28}{str(row['shape']):<22}"
                      f"{row['sparsity'] * 100:>9.2f}%")

        if args.finetune_epochs > 0:
            from train import evaluate, finetune
            logger.info(f"Fine-tuning for {args.finetune_epochs} epochs")
            loaders = _cifar10_loaders(args.data_dir)
            print(f"\nAccuracy before fine-tuning: "
                  f"{evaluate(pruned, loaders['test'], verbose=False):.2f}%")
            pruned, best = finetune(pruned, loaders["train"],
                                    epochs=args.finetune_epochs,
                                    pruner=pruner if args.method == "magnitude" else None,
                                    test_loader=loaders["test"])
            print(f"Best accuracy after fine-tuning: {best:.2f}%")

        if args.test_inference:
            logger.info("Running inference test")
            pruner.detach()
            predictions = get_classification(pruned, dummy_input, topk=3)
            print(f"\nTest output (top-3 class indices): {predictions}")

        logger.info(f"Saving pruned model to {args.pruned_path}")
        pruner.export(args.pruned_path, pruned)
        print(f"\nModel saved to {args.pruned_path}")
        logger.info("TinyP session completed successfully")

    except Exception as exc:
        logger.error(f"Error during pruning: {exc}")
        raise


if __name__ == "__main__":
    main(build_parser().parse_args())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_cli.py -v`
Expected: 3 passed

- [ ] **Step 5: Smoke-test the CLI end to end**

Run:
```bash
.venv/bin/python examples.py \
    --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --sparsity 0.9 --method magnitude \
    --test_inference --pruned_path /tmp/pruned_vgg.pth
```
Expected: prints both architectures, a per-layer sparsity table showing ~90% per layer, top-3 indices, and writes the checkpoint.

- [ ] **Step 6: Commit**

```bash
git add examples.py tests/test_cli.py
git commit -m "feat: add CLI for pruning, fine-tuning and export"
```

---

### Task 14: Run the real benchmark and record results

**Files:**
- Create: `docs/results.md`
- Modify: `logs/` (generated)

**Interfaces:**
- Consumes: everything
- Produces: measured numbers for the README's Demo section

- [ ] **Step 1: Full test suite must be green first**

Run: `.venv/bin/pytest -v`
Expected: all tests pass. Do not proceed on a red suite.

- [ ] **Step 2: Benchmark magnitude pruning at 90%**

Run:
```bash
.venv/bin/python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method magnitude --sparsity 0.9 --device cpu --eval \
    2>&1 | tee logs/bench-magnitude-0.9.txt
```
Record the table. Expect ~10x nonzero-size reduction, MACs and latency unchanged, and a large accuracy drop before fine-tuning.

- [ ] **Step 3: Benchmark structured pruning at 30%**

Run:
```bash
.venv/bin/python bench.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --device cpu --eval \
    2>&1 | tee logs/bench-structured-0.3.txt
```
Expect MACs 606 M → 305 M (1.99x) and a real latency reduction somewhat below 1.99x.

- [ ] **Step 4: Measure fine-tuning recovery for both methods**

Run:
```bash
.venv/bin/python examples.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method magnitude --sparsity 0.9 --finetune_epochs 5 \
    --pruned_path models/pruned-vgg-magnitude-0.9.pth 2>&1 | tee logs/finetune-magnitude.txt

.venv/bin/python examples.py --model_path models/vgg-cifar10/vgg.cifar.pretrained.pth \
    --arch vgg --method structured_conv --sparsity 0.3 --finetune_epochs 5 \
    --pruned_path models/pruned-vgg-structured-0.3.pth 2>&1 | tee logs/finetune-structured.txt
```

- [ ] **Step 5: Write `docs/results.md`**

Record, as a table: dense accuracy, per-method accuracy before and after fine-tuning, sparsity, dense size, nonzero size, MACs, CPU latency, plus the hardware the numbers came from (CPU model, RTX 4050, torch version). Note explicitly that magnitude pruning shows no latency change and why.

- [ ] **Step 6: Commit**

```bash
git add docs/results.md
git commit -m "docs: record VGG-CIFAR10 pruning benchmark results"
```

---

### Task 15: `README.md`

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: measured numbers from `docs/results.md`

- [ ] **Step 1: Write the README**

Mirror TinyQ's section order exactly: title, one-line description, **Key features**, **Project Structure**, **Quick Start** (1. Installation with `uv`, 2. Download assets, 3. Run pruning with a Python snippet), **Usage** (CLI mode, benchmarking), **Roadmap**, **Demo**, **Benchmark Demo**, **Contributing**, **License**, **Acknowledgments**.

Required content:

- Key features: train -> prune -> fine-tune pipeline over `nn.Conv2d` and `nn.Linear`, organized by criterion x granularity; four methods with a table stating which change tensor shapes; offline-first; built-in benchmarking; sparsity-aware fine-tuning.
- Quick Start snippet:
  ```python
  from tinyp import Pruner
  from utils import load_model

  model, _ = load_model("./models/vgg-cifar10/vgg.cifar.pretrained.pth", arch="vgg")
  pruner = Pruner(model)
  pruned = pruner.prune(sparsity=0.9, method="magnitude")
  print(pruner.summary())
  pruner.export("./pruned_model.pth", pruned)
  ```
- CLI args table: `--model_path`, `--arch`, `--sparsity`, `--method`, `--scope`, `--finetune_epochs`, `--test_inference`, `--pruned_path`.
- Roadmap, copied from the design spec §12.
- Demo: the before/after `print(model)` for `structured_conv`, showing `Conv2d(3, 64, ...)` → `Conv2d(3, 45, ...)`, with a sentence explaining that unstructured pruning changes the sparsity table rather than the architecture printout.
- Benchmark Demo: the real table from `docs/results.md`.
- Acknowledgments: MIT 6.5940 (TinyML and Efficient Deep Learning Computing), Han Lab, https://hanlab.mit.edu/courses; Lab 1 as the reference implementation; link to the author's `MIT-6.5940-Notes-Labs` repo; note TinyP is the pruning member of the `Tiny<X>` series alongside TinyQ.

- [ ] **Step 2: Verify every command in the README actually runs**

Execute each command block from a clean shell. Fix any that fail.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: write TinyP README with measured benchmark results"
```

---

## Self-Review

**Spec coverage:**

| Spec section | Task |
|---|---|
| §3 repo layout | 1, 3, 11 |
| §4 core API | 5, 8 |
| §5.1 magnitude, layer + global scope | 4, 5 |
| §5.2 structured_conv + resolver + attribute fix | 6, 7 |
| §5.3 structured_mask | 5 |
| §5 lottery_ticket stub | 5 |
| §6 fine-tuning, hooks + loop | 5 (`attach`/`apply`), 9 (`finetune`) |
| §7 metrics, two size numbers | 2, 12 |
| §8 testing, golden checks | 4 (mask), 7 (MACs), 6 (topology refusals), 5 (mask survival) |
| §9 offline-first assets | 11 |
| §10 CLI | 13 |
| §12 roadmap | 15 |
| §13 conventions | Global Constraints |

No gaps.

**Placeholder scan:** every step contains runnable code or an exact command. No TBD, no "handle edge cases", no "similar to Task N".

**Type consistency:** `fine_grained_prune(tensor, sparsity) -> Tensor[bool]` is used identically in Tasks 4, 5, 8. `_resolve_conv_chain -> list[(Conv2d, BatchNorm2d|None)]` is consumed with that exact shape in Task 7. `Pruner.prune(...)` keyword names match between Tasks 5, 12, 13. `profile_model` keys match between `_ROWS` in `compare` and the test assertions. `load_model` returns `(model, aux)` in Tasks 10, 12, 13.

**One known constraint carried forward:** the lab golden MAC test requires `torchprofile`; the fallback counter is asserted separately against analytically derived values (605,754,368 dense / 305,097,920 pruned).
