"""Locate and clone the compatible public reference projector."""
from __future__ import annotations
import copy
import torch.nn as nn


def find_multimodal_projector(model: nn.Module) -> nn.Module:
    candidates = (
        "multi_modal_projector",
        "model.multi_modal_projector",
        "model.mm_projector",
        "mm_projector",
    )
    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.Module):
            return obj
    matches = [
        module
        for name, module in model.named_modules()
        if name.endswith("mm_projector")
        or name.endswith("multi_modal_projector")
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Found multiple multimodal projectors: {len(matches)}"
        )
    raise ValueError("Could not locate a multimodal projector on the model")


def clone_multimodal_projector(model: nn.Module) -> nn.Module:
    """Clone the public base projector before loading a victim delta."""
    projector = copy.deepcopy(find_multimodal_projector(model)).eval()
    for parameter in projector.parameters():
        parameter.requires_grad_(False)
    return projector
