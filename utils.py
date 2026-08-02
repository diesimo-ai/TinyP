"""Model-analysis metrics and I/O helpers for TinyP.

Metric functions are adapted from MIT 6.5940 Lab 1, cells 16 and 94.
"""
import logging
import os
import time
from typing import Any, List, Optional, Tuple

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


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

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
    """Total parameter count. Adapted from MIT 6.5940 Lab 1, cell 16.

    ``count_nonzero_only`` is what makes unstructured pruning's compression
    visible: masking never changes ``numel()``, only the nonzero count.
    """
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
    reads slightly lower than torchprofile, which also traces BatchNorm and
    reduction ops at the ATen level. For the lab's VGG that gap is ~0.1%.
    """
    total = 0
    handles = []

    def conv_hook(module: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total
        out_elems_per_sample = out.numel() // out.shape[0]
        kernel = 1
        for dim in module.kernel_size:
            kernel *= dim
        total += out_elems_per_sample * (module.in_channels // module.groups) * kernel

    def linear_hook(module: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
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


# ---------------------------------------------------------------------------
# Model loading (offline-first) and inference helpers
# ---------------------------------------------------------------------------

def load_model(model_path: Optional[str], arch: Optional[str] = None,
               device: str = "cpu",
               torch_dtype: torch.dtype = torch.float32
               ) -> Tuple[nn.Module, Any]:
    """Load a model offline, from a registered arch or a Hugging Face directory.

    Never downloads anything. Use ``scripts/fetch_assets.py`` to obtain weights.

    Args:
        model_path: checkpoint file, HF model directory, or ``None`` to build
            ``arch`` with random weights.
        arch: key in ``models.ARCH_REGISTRY``. Required for checkpoint files.
        device: device to move the model to.
        torch_dtype: dtype for the loaded weights.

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
            # weights_only=True: the checkpoint holds tensors only, and the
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

    # Hugging Face directory — local files only, never hits the network.
    from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM,
                              AutoTokenizer)

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    architectures = str(getattr(config, "architectures", ""))
    loader = AutoModelForCausalLM if "CausalLM" in architectures else AutoModel
    model = loader.from_pretrained(model_path, local_files_only=True,
                                   torch_dtype=torch_dtype)
    try:
        aux = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    except Exception:
        aux = None
    return model.to(device), aux


def get_classification(model: nn.Module, inputs: torch.Tensor, topk: int = 1,
                       device: Optional[str] = None) -> List[List[int]]:
    """Top-k class indices per sample — the vision counterpart of get_generation.

    The device move stays outside ``inference_mode``; see the note in
    ``train.evaluate`` for why that placement matters.
    """
    resolved = torch.device(device) if device else next(model.parameters()).device
    model.to(resolved).eval()
    with torch.inference_mode():
        logits = model(inputs.to(resolved))
    return logits.topk(topk, dim=1).indices.tolist()


def get_generation(model: nn.Module, modality: str, input_data: Any,
                   tokenizer: Any = None, processor: Any = None,
                   device: Optional[str] = None,
                   max_new_tokens: int = 20) -> str:
    """Post-pruning inference smoke test. Mirrors TinyQ's get_generation."""
    resolved = torch.device(device) if device else next(model.parameters()).device
    model.to(resolved).eval()

    with torch.inference_mode():
        return _generate(model, modality, input_data, tokenizer, processor,
                         resolved, max_new_tokens)


def _generate(model: nn.Module, modality: str, input_data: Any, tokenizer: Any,
              processor: Any, resolved: torch.device,
              max_new_tokens: int) -> str:
    if modality == "text":
        if tokenizer is None:
            raise ValueError("Tokenizer must be provided for text modality")
        inputs = tokenizer(input_data, return_tensors="pt").to(resolved)
        pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 pad_token_id=pad_token_id)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    if modality in ("audio", "image", "video"):
        if processor is None:
            raise ValueError(f"Processor must be provided for {modality} modality")
        extra = {"sampling_rate": 16000} if modality == "audio" else {}
        inputs = processor(input_data, return_tensors="pt", **extra).to(resolved)
        outputs = model.generate(**inputs)
        return processor.decode(outputs[0], skip_special_tokens=True)

    raise ValueError(f"Unsupported modality: {modality}. "
                     "Available: text, audio, image, video")
