"""Load the released FFBA weights or a checkpoint saved during training."""

from collections.abc import Mapping

import torch

from .model import FFBA


def load_checkpoint(path, device="cpu"):
    """Load a tensor state dictionary or a checkpoint written by ``train.py``.

    ``model_state_dict`` and ``state_dict`` wrappers are accepted, as are
    ``module.`` prefixes from DistributedDataParallel. All model parameters
    must match; missing or unexpected keys are reported by PyTorch.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a state dictionary or a checkpoint containing one.")
    weights = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    if not isinstance(weights, Mapping) or not all(
        isinstance(key, str) and torch.is_tensor(value) for key, value in weights.items()
    ):
        raise ValueError("The model state must map parameter names to tensors.")
    state = {key.removeprefix("module."): value for key, value in weights.items()}
    if len(state) != len(weights):
        raise ValueError("Duplicate parameter names after removing the 'module.' prefix.")
    model = FFBA()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
