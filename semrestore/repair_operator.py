"""Exact reference-path repair operators for LoRA and multimodal projectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn
from torch.func import functional_call

from .causal_repair import LoraCausalController
from .hooks import find_multimodal_projector


PROJECTOR_MARKER = "mm_projector."


def _validate_unit_interval(value: float, name: str) -> float:
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return result


def _local_projector_name(key: str) -> str | None:
    if PROJECTOR_MARKER not in key:
        return None
    return key.split(PROJECTOR_MARKER, 1)[1]


@dataclass(frozen=True)
class ReferenceContract:
    """Audited relationship between a victim delta and its public reference."""

    non_lora_keys: tuple[str, ...]
    projector_keys: tuple[str, ...]
    unexpected_non_lora_keys: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.unexpected_non_lora_keys

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "non_lora_keys": list(self.non_lora_keys),
            "projector_keys": list(self.projector_keys),
            "unexpected_non_lora_keys": list(self.unexpected_non_lora_keys),
        }


def audit_non_lora_reference_contract(
    raw_state: Mapping[str, torch.Tensor],
    reference_projector: nn.Module,
    *,
    reject_unexpected: bool = True,
) -> ReferenceContract:
    """Require every learned non-LoRA tensor to belong to the projector.

    Shadowcast's official LoRA recipe trains the multimodal projector alongside
    LoRA. Silently accepting additional trainable tensors would make the
    purported public-reference path retain unmodelled victim state.
    """

    reference_state = reference_projector.state_dict()
    local_to_raw: dict[str, str] = {}
    unexpected: list[str] = []
    for key, value in raw_state.items():
        local_name = _local_projector_name(str(key))
        if local_name is None:
            unexpected.append(str(key))
            continue
        if local_name in local_to_raw:
            raise ValueError(f"Duplicate projector tensor in non-LoRA state: {local_name}")
        if local_name not in reference_state:
            raise ValueError(f"Unknown projector tensor in non-LoRA state: {key}")
        if tuple(value.shape) != tuple(reference_state[local_name].shape):
            raise ValueError(
                f"Projector tensor shape mismatch for {key}: "
                f"{tuple(value.shape)} != {tuple(reference_state[local_name].shape)}"
            )
        local_to_raw[local_name] = str(key)

    missing = set(reference_state) - set(local_to_raw)
    if missing:
        raise ValueError(f"Victim non-LoRA state is missing projector tensors: {sorted(missing)}")
    contract = ReferenceContract(
        non_lora_keys=tuple(sorted(str(key) for key in raw_state)),
        projector_keys=tuple(sorted(local_to_raw)),
        unexpected_non_lora_keys=tuple(sorted(unexpected)),
    )
    if reject_unexpected and not contract.passed:
        raise ValueError(
            "Victim non-LoRA state contains unsupported learned tensors: "
            f"{list(contract.unexpected_non_lora_keys)}"
        )
    return contract


def projector_state_from_non_lora(
    raw_state: Mapping[str, torch.Tensor],
    reference_projector: nn.Module,
) -> dict[str, torch.Tensor]:
    """Return a strict projector-local state from a non-LoRA checkpoint."""

    audit_non_lora_reference_contract(raw_state, reference_projector)
    local_state = {
        _local_projector_name(str(key)): value for key, value in raw_state.items()
    }
    if any(name is None for name in local_state):
        raise RuntimeError("Reference contract accepted a non-projector tensor")
    return {str(name): value for name, value in local_state.items()}


def blend_projector_state(
    victim_state: Mapping[str, torch.Tensor],
    reference_state: Mapping[str, torch.Tensor],
    alpha: float,
    *,
    detach: bool = False,
) -> dict[str, torch.Tensor]:
    """Interpolate projector parameters using the deployment-time operator."""

    amount = _validate_unit_interval(alpha, "projector alpha")
    if set(victim_state) != set(reference_state):
        missing = sorted(set(victim_state) - set(reference_state))
        extra = sorted(set(reference_state) - set(victim_state))
        raise ValueError(
            f"Projector state keys differ; victim_only={missing}, reference_only={extra}"
        )
    result: dict[str, torch.Tensor] = {}
    for name, victim in victim_state.items():
        reference = reference_state[name]
        if tuple(victim.shape) != tuple(reference.shape):
            raise ValueError(
                f"Projector tensor shape mismatch for {name}: "
                f"{tuple(victim.shape)} != {tuple(reference.shape)}"
            )
        source = reference.to(device=victim.device, dtype=torch.float32)
        blended = torch.lerp(victim.float(), source, amount).to(dtype=victim.dtype)
        result[name] = blended.detach().clone() if detach else blended
    return result


def apply_projector_interpolation(
    model: nn.Module, reference_projector: nn.Module, alpha: float
) -> None:
    """Materialize the exact parameter-space projector interpolation."""

    victim = find_multimodal_projector(model)
    blended = blend_projector_state(
        victim.state_dict(), reference_projector.state_dict(), alpha, detach=True
    )
    incompatible = victim.load_state_dict(blended, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("Strict projector interpolation unexpectedly became incompatible")


def repaired_non_lora_state(
    raw_state: Mapping[str, torch.Tensor],
    reference_projector: nn.Module,
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Create the serialized non-LoRA state for the exact repaired projector."""

    audit_non_lora_reference_contract(raw_state, reference_projector)
    victim_local = {
        _local_projector_name(str(key)): value for key, value in raw_state.items()
    }
    if any(name is None for name in victim_local):
        raise RuntimeError("Reference contract accepted a non-projector tensor")
    blended = blend_projector_state(
        victim_local, reference_projector.state_dict(), alpha, detach=True
    )
    return {
        str(key): blended[_local_projector_name(str(key))].cpu()
        for key in raw_state
    }


def materialized_non_lora_state(
    raw_state: Mapping[str, torch.Tensor], projector: nn.Module
) -> dict[str, torch.Tensor]:
    """Serialize the projector parameters actually active in memory.

    Recomputing the interpolation from the raw checkpoint can round through a
    different dtype than the deployed model. Mapping the already materialized
    projector back to the official non-LoRA keys preserves exact reload
    behavior while retaining the strict key/shape contract.
    """

    audit_non_lora_reference_contract(raw_state, projector)
    materialized = projector.state_dict()
    return {
        str(key): materialized[_local_projector_name(str(key))].detach().clone().cpu()
        for key in raw_state
    }


class ParameterProjectorController:
    """Evaluate parameter interpolation without mutating the victim projector."""

    def __init__(self, reference_projector: nn.Module, rollback_alpha: float = 1.0):
        self.reference_projector = reference_projector.eval()
        for parameter in self.reference_projector.parameters():
            parameter.requires_grad_(False)
        self.rollback_alpha = _validate_unit_interval(
            rollback_alpha, "projector rollback_alpha"
        )
        self.mode = "off"
        self._handle: torch.utils.hooks.RemovableHandle | None = None

    def register(self, model: nn.Module) -> None:
        if self._handle is not None:
            raise RuntimeError("ParameterProjectorController is already registered")
        projector = find_multimodal_projector(model)
        self._handle = projector.register_forward_hook(self._hook)

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def set_mode(self, mode: str) -> None:
        if mode not in {"off", "rollback"}:
            raise ValueError("ParameterProjectorController supports only off/rollback")
        self.mode = mode

    @staticmethod
    def _unwrap(output):
        if torch.is_tensor(output):
            return output, lambda value: value
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            return output[0], lambda value: (value, *output[1:])
        if isinstance(output, list) and output and torch.is_tensor(output[0]):
            return output[0], lambda value: [value, *output[1:]]
        raise TypeError(f"Unsupported projector output type: {type(output)!r}")

    def _hook(self, module: nn.Module, inputs, output):
        if self.mode == "off" or self.rollback_alpha == 0.0:
            return output
        tensor, rebuild = self._unwrap(output)
        reference_parameter = next(self.reference_projector.parameters(), None)
        if reference_parameter is not None and reference_parameter.device != tensor.device:
            self.reference_projector.to(tensor.device)
        victim_state = module.state_dict(keep_vars=True)
        reference_state = self.reference_projector.state_dict(keep_vars=True)
        blended = blend_projector_state(
            victim_state, reference_state, self.rollback_alpha, detach=False
        )
        with torch.inference_mode():
            value = functional_call(self.reference_projector, blended, inputs)
        replacement, _ = self._unwrap(value)
        if replacement.shape != tensor.shape:
            raise ValueError(
                f"Interpolated projector shape differs: {replacement.shape} vs {tensor.shape}"
            )
        return rebuild(replacement.to(device=tensor.device, dtype=tensor.dtype))


@dataclass(frozen=True)
class RepairConfig:
    """One fully specified repair in the exact reference intervention space."""

    name: str
    projector_alpha: float
    lora_factors: Mapping[str, float]

    def validate(self, known_sites: set[str]) -> None:
        _validate_unit_interval(self.projector_alpha, "projector alpha")
        if set(self.lora_factors) != known_sites:
            missing = sorted(known_sites - set(self.lora_factors))
            extra = sorted(set(self.lora_factors) - known_sites)
            raise ValueError(f"RepairConfig LoRA sites differ; missing={missing}, extra={extra}")
        for name, value in self.lora_factors.items():
            _validate_unit_interval(float(value), f"LoRA factor for {name}")


class ReferenceRepairOperator:
    """Apply and materialize one exact projector-plus-LoRA repair state."""

    def __init__(
        self,
        model: nn.Module,
        reference_projector: nn.Module,
        lora: LoraCausalController | None = None,
    ):
        self.model = model
        self.reference_projector = reference_projector
        self.lora = lora or LoraCausalController(model)
        self.projector = ParameterProjectorController(reference_projector)
        self.projector.register(model)
        self._materialized = False

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(site.name for site in self.lora.sites)

    def apply(self, config: RepairConfig) -> None:
        if self._materialized:
            raise RuntimeError("A materialized repair operator cannot be reused")
        config.validate(set(self.sites))
        self.lora.apply(config.lora_factors)
        self.projector.rollback_alpha = float(config.projector_alpha)
        self.projector.set_mode("off" if config.projector_alpha == 0.0 else "rollback")

    def materialize(
        self,
        config: RepairConfig,
        raw_non_lora: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        self.apply(config)
        self.lora.materialize()
        self.projector.set_mode("off")
        self.projector.remove()
        apply_projector_interpolation(
            self.model, self.reference_projector, config.projector_alpha
        )
        self._materialized = True
        return materialized_non_lora_state(
            raw_non_lora, find_multimodal_projector(self.model)
        )
