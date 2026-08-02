import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import onnx
from torchprofile import profile_macs


# =====================================================================================
# Model efficiency metrics
# =====================================================================================

Byte = 8
KiB = 1024 * Byte
MiB = 1024 * KiB
GiB = 1024 * MiB

def calc_parameters(model: nn.Module) -> float:
    """Calculates the number of trainable parameters in a PyTorch model."""
    num_params = 0
    for param in model.parameters():
        if param.requires_grad:
        num_params += param.numel()
    return num_params

# num_params = calc_parameters(model)
# print("#Params:", num_params)

def calc_size(num_params: float) -> float:
    """Calculates the size of the model in megabytes (MB)."""
    return num_params * 4 / (1024 ** 2)  # Assuming 4 bytes per parameter (float32)

def calc_macs(model: nn.Module, input_size: tuple = (1, 3, 32, 32)) -> float:
    """Calculates the number of MACs (Multiply-Accumulate Operations) for a given model."""
    num_macs = profile_macs(model, torch.zeros(*input_size).cuda())
    return num_macs

# num_macs = calc_macs(model)
# print("#MACs:", num_macs)

def calc_flops(model: nn.Module, input_size: tuple = (1, 3, 32, 32)) -> float:
    """Calculates the number of FLOPs (Floating Point Operations) for a given model."""
    num_macs = calc_macs(model, input_size)
    num_flops = num_macs * 2  # Each MAC is typically counted as 2 FLOPs (1 multiply + 1 add)
    return num_flops

# num_flops = calc_flops(model)
# print("#FLOPs:", num_flops)
    
def get_model_macs(model, inputs) -> int:
    return profile_macs(model, inputs)


def get_sparsity(tensor: torch.Tensor) -> float:
    """
    calculate the sparsity of the given tensor
        sparsity = #zeros / #elements = 1 - #nonzeros / #elements
    """
    return 1 - float(tensor.count_nonzero()) / tensor.numel()


def get_model_sparsity(model: nn.Module) -> float:
    """
    calculate the sparsity of the given model
        sparsity = #zeros / #elements = 1 - #nonzeros / #elements
    """
    num_nonzeros, num_elements = 0, 0
    for param in model.parameters():
        num_nonzeros += param.count_nonzero()
        num_elements += param.numel()
    return 1 - float(num_nonzeros) / num_elements

def get_num_parameters(model: nn.Module, count_nonzero_only=False) -> int:
    """
    calculate the total number of parameters of model
    :param count_nonzero_only: only count nonzero weights
    """
    num_counted_elements = 0
    for param in model.parameters():
        if count_nonzero_only:
            num_counted_elements += param.count_nonzero()
        else:
            num_counted_elements += param.numel()
    return num_counted_elements


def get_model_size(model: nn.Module, data_width=32, count_nonzero_only=False) -> int:
    """
    calculate the model size in bits
    :param data_width: #bits per element
    :param count_nonzero_only: only count nonzero weights
    """
    return get_num_parameters(model, count_nonzero_only) * data_width


# =====================================================================================
# Model Save/Export (for Inference) 
# =====================================================================================
"""
    # Separate Functions for Model Export
    # As requested, here are individual functions for each model export method, 
    # making them modular and independently callable.

    # There are several ways to save a trained PyTorch model for later inference:
    # 1.  **Saving the `state_dict`**: This is the most common and recommended way to save a PyTorch model. 
    # It saves only the learnable parameters (weights and biases), not the model architecture. 
    # To load it, you need to define the model architecture first.
    # 2.  **Saving the entire model**: This method saves both the model's architecture and its parameters. 
    # It's simpler to load but can be less flexible and sometimes lead to issues with different PyTorch versions or Python environments.
    # 3.  **Exporting to ONNX**: ONNX (Open Neural Network Exchange) is an open standard that defines a common set of operators and 
    # a common file format to represent deep learning models. Exporting to ONNX allows your model 
    # to be used with various inference engines and frameworks outside of PyTorch.
"""


from xml.parsers.expat import model


def save_state_dict(model: torch.nn.Module, dataflow: DataLoader, prefix: str = "vgg_cifar10"):
    """Saves and loads the model's state_dict, then performs example inference."""
    print(f"\n--- Saving/Loading state_dict for {prefix} ---")
    state_dict_path = f"{prefix}_state_dict.pt"
    torch.save(model.state_dict(), state_dict_path)
    print(f"Model state_dict saved to {state_dict_path}")

    # To load it, you first need to instantiate the model class
    loaded_model_state_dict = VGG().cuda()
    loaded_model_state_dict.load_state_dict(torch.load(state_dict_path))
    loaded_model_state_dict.eval()
    print("Model state_dict loaded successfully!")
    with torch.no_grad():
        test_inputs, _ = next(iter(dataflow["test"]))
        test_inputs = test_inputs.cuda()
        test_outputs_state_dict = loaded_model_state_dict(test_inputs)
        print(f"Example output shape from state_dict loaded model: {test_outputs_state_dict.shape}")
    print(f"--- state_dict operations for {prefix} complete ---")

def save_full_model(model: torch.nn.Module, dataflow: DataLoader, prefix: str = "vgg_cifar10"):
    """Saves and loads the entire model, then performs example inference."""
    print(f"\n--- Saving/Loading full model for {prefix} ---")
    full_model_path = f"{prefix}_full_model.pt"
    torch.save(model, full_model_path)
    print(f"Entire model saved to {full_model_path}")

    loaded_full_model = torch.load(full_model_path)
    loaded_full_model.eval()
    print("Entire model loaded successfully!")

    with torch.no_grad():
        test_inputs, _ = next(iter(dataflow["test"]))
        test_inputs = test_inputs.cuda()
        test_outputs_full_model = loaded_full_model(test_inputs)
        print(f"Example output shape from full loaded model: {test_outputs_full_model.shape}")
    print(f"--- Full model operations for {prefix} complete ---")

def export_to_onnx(model: torch.nn.Module, prefix: str = "vgg_cifar10"):
    """Exports the model to ONNX format and verifies it."""
    print(f"\n--- Exporting to ONNX for {prefix} ---")
    onnx_path = f"{prefix}.onnx"
    dummy_input = torch.randn(1, 3, 32, 32).cuda() # Batch size 1, 3 channels, 32x32 image

    torch.onnx.export(model,               # Model to export
                      dummy_input,         # Dummy input for tracing
                      onnx_path,           # Where to save the ONNX model
                      export_params=True,  # Store the trained parameter weights inside the model file
                      opset_version=11,    # The ONNX version to export the model to
                      do_constant_folding=True, # Whether to execute constant folding for optimization
                      input_names = ['input'],   # The name to assign to the input node
                      output_names = ['output'], # The name to assign to the output node
                      dynamic_axes={'input' : {0 : 'batch_size'},    # Variable batch size
                                    'output' : {0 : 'batch_size'}})

    print(f"Model exported to ONNX format at {onnx_path}")

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model check successful!")
    print(f"--- ONNX export for {prefix} complete ---")

if __name__ == "__main__":
    
    
    # Call the function to save and load state_dict
    save_state_dict(model, dataflow, prefix="my_vgg_model")

    # Call the function to save and load the full model
    save_full_model(model, dataflow, prefix="my_vgg_model")

    # Call the function to export to ONNX
    export_to_onnx(model, prefix="my_vgg_model")
