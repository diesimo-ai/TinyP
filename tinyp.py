"""TinyP — a lightweight post-training pruning module for PyTorch models.

Refactored from MIT 6.5940 (TinyML and Efficient Deep Learning Computing),
Lab 1: Pruning. https://hanlab.mit.edu/courses

TinyP implements the train -> prune -> fine-tune pipeline, starting from an
already-trained dense model. Each method is a choice on two axes:

* **Criterion** — which weights to remove. Currently weight magnitude ``|W|``,
  per-layer or global. Taylor (first-order) and Hessian (second-order)
  saliency are future work.
* **Granularity** — what structure the sparsity has, which is what decides
  whether a speedup is even possible:

  - *Unstructured / fine-grained* (``magnitude``, ``structured_mask``) zeroes
    weights in place and retains masks. Tensor shapes never change, so dense
    kernels do identical work and indirection overhead cancels the rest:
    no speedup without sparse-aware hardware. The win is compression.
  - *Structured / filter-level* (``structured_conv``) physically resizes
    tensors, leaving a smaller dense layer that standard hardware
    accelerates immediately. It only applies to models whose conv layers form
    a plain chain; anything else is refused rather than silently corrupted.
"""
import copy
import operator
import warnings
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from utils import get_sparsity, setup_logging

__all__ = [
    "Pruner",
    "fine_grained_prune",
    "channel_prune",
    "apply_channel_sorting",
    "get_input_channel_importance",
    "get_num_channels_to_keep",
    "UnsupportedTopologyError",
]


class UnsupportedTopologyError(RuntimeError):
    """Raised when structured pruning cannot safely handle a model's graph."""


# ---------------------------------------------------------------------------
# Fine-grained (unstructured) pruning
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Graph analysis for structured pruning
# ---------------------------------------------------------------------------

def _trace_execution_order(model: nn.Module,
                           example_input: torch.Tensor) -> List[Tuple[str, nn.Module]]:
    """Record Conv2d/BatchNorm2d/Linear modules in true dataflow order.

    ``named_modules()`` yields *definition* order, which does not match
    execution order on non-trivial models. Forward hooks give the real thing.
    """
    order: List[Tuple[str, nn.Module]] = []
    counts: Dict[str, int] = defaultdict(int)
    handles = []

    # Follow the model rather than demanding the caller pre-place the input;
    # a CPU example_input against a CUDA model is an easy mistake to make.
    try:
        example_input = example_input.to(next(model.parameters()).device)
    except StopIteration:
        pass

    def make_hook(name: str) -> Callable:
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
    operator.add, operator.iadd, torch.add,
    operator.mul, torch.mul, torch.cat,
)


def _detect_branching(model: nn.Module) -> Optional[List[str]]:
    """Find tensor-merging ops via torch.fx.

    Returns a list of offending op names, an empty list if the graph is a plain
    chain, or ``None`` if the model could not be traced at all.
    """
    try:
        graph_module = torch.fx.symbolic_trace(model)
    except Exception:
        return None

    found: List[str] = []
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target in _BRANCHING_TARGETS:
            found.append(getattr(node.target, "__name__", str(node.target)))
        elif node.op == "call_method" and node.target in ("add", "add_", "mul", "mul_"):
            found.append(f"Tensor.{node.target}")
    return found


def _resolve_conv_chain(model: nn.Module, example_input: torch.Tensor
                        ) -> List[Tuple[nn.Conv2d, Optional[nn.BatchNorm2d]]]:
    """Resolve a model into a linear chain of ``(conv, bn_or_None)`` pairs.

    Generalizes MIT 6.5940 Lab 1, cell 79, which hardcoded ``model.backbone``
    as a flat ``nn.Sequential`` and zipped ``all_convs[i]`` with ``all_bns[i]``.
    That works for VGG and silently corrupts anything else, so this raises
    ``UnsupportedTopologyError`` instead of guessing.
    """
    order = _trace_execution_order(model, example_input)

    branches = _detect_branching(model)
    if branches:
        raise UnsupportedTopologyError(
            f"model contains tensor-merging ops {sorted(set(branches))}, i.e. a "
            "residual connection or branch. Resizing one path would break the "
            "other. Use method='structured_mask' or method='magnitude'."
        )

    # Pair each conv with an immediately-following BatchNorm, if present.
    chain: List[Tuple[nn.Conv2d, Optional[nn.BatchNorm2d]]] = []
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
        warnings.warn(
            "torch.fx could not trace this model, so branch detection was "
            "skipped. The conv chain passed structural checks, but verify the "
            "pruned model's outputs before trusting them.",
            RuntimeWarning,
            stacklevel=2,
        )
    return chain


# ---------------------------------------------------------------------------
# Channel (structured) pruning
# ---------------------------------------------------------------------------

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

    Adapted from MIT 6.5940 Lab 1, cell 86, generalized to any resolvable
    chain. Permuting a conv's output channels, its BatchNorm's four tensors and
    the next conv's input channels together is an exact equivalence transform —
    the model's outputs are unchanged, but the channels that ``channel_prune``
    keeps (the first k) are now the important ones.
    """
    model = copy.deepcopy(model)
    chain = _resolve_conv_chain(model, example_input)

    for i_conv in range(len(chain) - 1):
        prev_conv, prev_bn = chain[i_conv]
        next_conv, _next_bn = chain[i_conv + 1]

        # Importance is always computed from the *next* conv's input channels.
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
def channel_prune(model: nn.Module,
                  prune_ratio: Union[float, Sequence[float]],
                  example_input: torch.Tensor,
                  sort_channels: bool = True) -> nn.Module:
    """Remove output channels from every conv in the model's chain.

    Adapted from MIT 6.5940 Lab 1, cell 79. Two deliberate improvements over
    the lab:

    1. The conv chain is resolved from execution order rather than assuming
       ``model.backbone`` is a flat ``nn.Sequential``.
    2. Sliced tensors are cloned and module attributes (``out_channels``,
       ``in_channels``, ``num_features``) are updated. The lab uses
       ``set_`` on a slice, which leaves the parameter as a *view* into the
       original storage — ``print(model)`` keeps showing the old shapes, and
       ``torch.save`` serializes the full underlying storage, so an exported
       "pruned" checkpoint would still be full size.

    Args:
        model: source model; deep-copied, never mutated.
        prune_ratio: uniform float, or a sequence of length ``n_convs - 1``.
        example_input: one sample used to trace the graph.
        sort_channels: rank channels by importance before keeping the first k.

    Returns:
        A new model with physically smaller conv/BN tensors.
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
        raise TypeError("prune_ratio must be a float or a sequence of floats")

    # The final conv's output is left intact — resizing it would require
    # resizing the classifier too. The lab makes the same choice.
    for i_ratio, p_ratio in enumerate(ratios):
        prev_conv, prev_bn = chain[i_ratio]
        next_conv, _ = chain[i_ratio + 1]
        n_keep = get_num_channels_to_keep(prev_conv.out_channels, p_ratio)

        prev_conv.weight.set_(prev_conv.weight.detach()[:n_keep].clone())
        if prev_conv.bias is not None:
            prev_conv.bias.set_(prev_conv.bias.detach()[:n_keep].clone())
        prev_conv.out_channels = n_keep

        if prev_bn is not None:
            prev_bn.weight.set_(prev_bn.weight.detach()[:n_keep].clone())
            prev_bn.bias.set_(prev_bn.bias.detach()[:n_keep].clone())
            prev_bn.running_mean.set_(
                prev_bn.running_mean.detach()[:n_keep].clone())
            prev_bn.running_var.set_(
                prev_bn.running_var.detach()[:n_keep].clone())
            prev_bn.num_features = n_keep

        next_conv.weight.set_(next_conv.weight.detach()[:, :n_keep].clone())
        next_conv.in_channels = n_keep

    return model


# ---------------------------------------------------------------------------
# Pruner workflow
# ---------------------------------------------------------------------------

_METHODS = ("magnitude", "structured_conv", "structured_mask", "lottery_ticket")


class Pruner:
    """Post-training pruning facade.

    Unstructured methods zero weights in place and retain masks, so a pruned
    model has exactly the original forward cost. Structured methods physically
    resize tensors (see :func:`channel_prune`).

    Example:
        >>> pruner = Pruner(model)
        >>> pruned = pruner.prune(sparsity=0.9, method="magnitude")
        >>> pruner.summary()[0]["sparsity"]
        0.9
    """

    def __init__(self, model: nn.Module, logger=None) -> None:
        self.model = model
        self.masks: Dict[str, torch.Tensor] = {}
        self.method: Optional[str] = None
        self._handles: List = []

        self.logger = setup_logging("pruner", "logs")
        self.main_logger = logger
        if self.main_logger:
            self.main_logger.info("Pruner Module object created")

    # -- selection ---------------------------------------------------------

    def _target_params(self, layer_types: Sequence[str],
                       exclude: Optional[Sequence[str]]
                       ) -> List[Tuple[str, nn.Module, torch.Tensor]]:
        """Collect ``(param_name, module, param)`` for every prunable weight."""
        excluded = tuple(exclude or ())
        wanted = tuple(layer_types)
        targets = []
        for mod_name, module in self.model.named_modules():
            if type(module).__name__ not in wanted:
                continue
            if any(token in mod_name for token in excluded):
                continue
            weight = getattr(module, "weight", None)
            if weight is None:
                continue
            targets.append((f"{mod_name}.weight", module, weight))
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
            scope: ``"layer"`` for a per-tensor threshold (the lab's default)
                or ``"global"`` for one threshold across all selected weights.
            sparsity_dict: per-parameter sparsity; overrides ``sparsity``.
            exclude: substrings of module names to skip.
            example_input: required by ``structured_conv`` to trace the graph.

        Returns:
            The pruned model. For ``structured_conv`` this is a new object;
            for the other methods it is ``self.model``, modified in place.
        """
        if method not in _METHODS:
            raise ValueError(f"Supported methods: {_METHODS}")
        if method == "lottery_ticket":
            raise NotImplementedError(
                "lottery_ticket is a stub. Implement iterative magnitude "
                "pruning (Frankle & Carbin, 2019): prune, rewind the surviving "
                "weights to their initialisation, retrain, repeat."
            )
        if scope not in ("layer", "global"):
            raise ValueError("scope must be 'layer' or 'global'")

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

        self.logger.info("Pruning completed successfully")
        print("Pruning completed!")
        return self.model

    def _prune_unstructured(self, sparsity: float, layer_types: Sequence[str],
                            scope: str,
                            sparsity_dict: Optional[Dict[str, float]],
                            exclude: Optional[Sequence[str]]) -> None:
        targets = self._target_params(layer_types, exclude)
        if scope == "global" and sparsity_dict is None:
            self._prune_global(targets, sparsity)
            return
        for name, _module, param in targets:
            rate = (sparsity_dict or {}).get(name, sparsity)
            self.masks[name] = fine_grained_prune(param.detach(), rate)

    @torch.no_grad()
    def _prune_global(self, targets, sparsity: float) -> None:
        """Apply one magnitude threshold across every selected weight.

        Not in the lab, which is layer-wise only. Global scope naturally
        allocates more sparsity to layers whose weights are small in magnitude.
        """
        sparsity = min(max(0.0, sparsity), 1.0)
        if sparsity == 0.0:
            for name, _module, param in targets:
                self.masks[name] = torch.ones_like(param, dtype=torch.bool)
            return

        flat = torch.cat([p.detach().abs().flatten() for _n, _m, p in targets])
        num_zeros = round(flat.numel() * sparsity)
        threshold = flat.min() - 1 if num_zeros == 0 \
            else torch.kthvalue(flat, num_zeros)[0]

        for name, _module, param in targets:
            mask = param.detach().abs() > threshold
            param.detach().mul_(mask)
            self.masks[name] = mask

    @torch.no_grad()
    def _prune_structured_mask(self, sparsity: float,
                               layer_types: Sequence[str],
                               exclude: Optional[Sequence[str]]) -> None:
        """Zero whole output channels without resizing.

        Runs on any architecture, including ones ``structured_conv`` refuses.
        Provides no speedup — it is an analysis tool and an honest fallback.
        """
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
        """Re-assert every retained mask. Adapted from MIT 6.5940 Lab 1, cell 47.

        Call after each optimizer step during fine-tuning, or gradient updates
        will resurrect the pruned weights.

        Masks are allocated on whichever device the model occupied at prune
        time, which is typically CPU, while fine-tuning happens on an
        accelerator. Migrated masks are cached so the transfer happens once
        rather than on every optimizer step.
        """
        target = model if model is not None else self.model
        for name, param in target.named_parameters():
            mask = self.masks.get(name)
            if mask is None:
                continue
            if mask.device != param.device:
                mask = mask.to(param.device)
                self.masks[name] = mask
            param.mul_(mask)

    def attach(self, model: Optional[nn.Module] = None) -> None:
        """Re-assert masks before every forward pass.

        Use during fine-tuning when you do not control the optimizer loop. Adds
        one multiply per pruned tensor per forward — call :meth:`detach` before
        benchmarking or exporting.
        """
        target = model if model is not None else self.model
        self.detach()

        def _reassert(module: nn.Module, _inputs) -> None:
            self.apply(module)

        self._handles.append(target.register_forward_pre_hook(_reassert))

    def detach(self) -> None:
        """Remove hooks registered by :meth:`attach`."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def summary(self) -> List[Dict]:
        """Per-layer sparsity report.

        Unstructured pruning does not change ``print(model)``, so this table is
        the before/after view for those methods.
        """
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

    @torch.no_grad()
    def sensitivity_scan(self, eval_fn: Callable[[nn.Module], float],
                         scan_start: float = 0.4, scan_end: float = 1.0,
                         step: float = 0.1,
                         layer_types: Sequence[str] = ("Conv2d", "Linear"),
                         exclude: Optional[Sequence[str]] = None,
                         verbose: bool = True
                         ) -> Tuple[List[float], Dict[str, List[float]]]:
        """Measure each layer's accuracy sensitivity to increasing sparsity.

        Adapted from MIT 6.5940 Lab 1, cell 52. Prunes one layer at a time,
        evaluates, then restores that layer before moving on. The result feeds
        ``prune(sparsity_dict=...)``.

        Args:
            eval_fn: callable taking the model and returning an accuracy float.

        Returns:
            ``(sparsities, {param_name: [accuracy per sparsity]})``
        """
        sparsities: List[float] = []
        value = scan_start
        while value < scan_end - 1e-9:
            sparsities.append(round(value, 4))
            value += step

        curves: Dict[str, List[float]] = {}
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

    def export(self, path: str, model: Optional[nn.Module] = None) -> None:
        """Save the pruned model's state dict."""
        target = model if model is not None else self.model
        if target is None:
            raise ValueError("No pruned model available. Run prune() first.")
        torch.save(target.state_dict(), path)
