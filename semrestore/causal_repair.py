"""Counterfactual controls for sparse LoRA pathway repair."""

from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping

import torch
import torch.nn as nn


_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_FAMILY_BY_SUFFIX = {
    "q_proj": "q_proj",
    "k_proj": "k_proj",
    "v_proj": "v_proj",
    "o_proj": "o_proj",
    "gate_proj": "gate_proj",
    "up_proj": "up_proj",
    "down_proj": "down_proj",
}


@dataclass(frozen=True)
class LoraSite:
    """One LoRA-injected linear module in a transformer layer."""

    name: str
    layer: int
    family: str
    adapters: tuple[str, ...]

    @property
    def pathway(self) -> str:
        if self.family in {"q_proj", "k_proj", "v_proj"}:
            return "attn_qkv"
        if self.family == "o_proj":
            return "attn_out"
        return "mlp"


def _adapter_names(module: nn.Module) -> tuple[str, ...]:
    lora_a = getattr(module, "lora_A", None)
    if lora_a is None:
        return ()
    if hasattr(lora_a, "keys"):
        return tuple(str(key) for key in lora_a.keys())
    return ("default",)


def discover_lora_sites(model: nn.Module) -> list[LoraSite]:
    """Find supported PEFT LoRA sites without depending on a PEFT version."""

    sites: list[LoraSite] = []
    for name, module in model.named_modules():
        adapters = _adapter_names(module)
        if not adapters or not hasattr(module, "lora_B"):
            continue
        match = _LAYER_PATTERN.search(name)
        family = next(
            (value for suffix, value in _FAMILY_BY_SUFFIX.items()
             if name.endswith(suffix)),
            None,
        )
        if match is None or family is None:
            continue
        sites.append(
            LoraSite(
                name=name,
                layer=int(match.group(1)),
                family=family,
                adapters=adapters,
            )
        )
    sites.sort(key=lambda item: (item.layer, item.family, item.name))
    return sites


class LoraCausalController:
    """Apply reversible, site-specific interventions to PEFT LoRA deltas.

    PEFT 0.4 stores scaling as a dictionary, while later versions expose
    slightly different containers. This controller only relies on the public
    module attributes shared by those versions and restores exact originals
    after every counterfactual intervention.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.sites = discover_lora_sites(model)
        if not self.sites:
            raise ValueError("No supported LoRA sites were found")
        modules = dict(model.named_modules())
        self._modules = {site.name: modules[site.name] for site in self.sites}
        self._original = {
            site.name: {
                adapter: self._read_scaling(self._modules[site.name], adapter)
                for adapter in site.adapters
            }
            for site in self.sites
        }
        self._factors = {site.name: 1.0 for site in self.sites}

    @staticmethod
    def _read_scaling(module: nn.Module, adapter: str) -> float:
        scaling = getattr(module, "scaling")
        if isinstance(scaling, Mapping) or hasattr(scaling, "keys"):
            return float(scaling[adapter])
        return float(scaling)

    @staticmethod
    def _write_scaling(module: nn.Module, adapter: str, value: float) -> None:
        scaling = getattr(module, "scaling")
        if isinstance(scaling, Mapping) or hasattr(scaling, "keys"):
            scaling[adapter] = value
        else:
            module.scaling = value

    def reset(self) -> None:
        for site in self.sites:
            module = self._modules[site.name]
            for adapter, value in self._original[site.name].items():
                self._write_scaling(module, adapter, value)
            self._factors[site.name] = 1.0

    def select(
        self,
        *,
        layers: Iterable[int] | None = None,
        families: Iterable[str] | None = None,
        pathways: Iterable[str] | None = None,
    ) -> list[str]:
        layer_set = None if layers is None else set(layers)
        family_set = None if families is None else set(families)
        pathway_set = None if pathways is None else set(pathways)
        return [
            site.name
            for site in self.sites
            if (layer_set is None or site.layer in layer_set)
            and (family_set is None or site.family in family_set)
            and (pathway_set is None or site.pathway in pathway_set)
        ]

    def apply(self, factors: Mapping[str, float], *, reset: bool = True) -> None:
        unknown = set(factors) - set(self._modules)
        if unknown:
            raise KeyError(f"Unknown LoRA sites: {sorted(unknown)}")
        if any(not 0.0 <= float(value) <= 1.0 for value in factors.values()):
            raise ValueError("LoRA repair factors must lie in [0, 1]")
        if reset:
            self.reset()
        for name, factor_value in factors.items():
            factor = float(factor_value)
            module = self._modules[name]
            for adapter, original in self._original[name].items():
                self._write_scaling(module, adapter, original * factor)
            self._factors[name] = factor

    @contextlib.contextmanager
    def intervention(
        self, factors: Mapping[str, float]
    ) -> Iterator[None]:
        previous = dict(self._factors)
        self.apply(factors)
        try:
            yield
        finally:
            self.apply(previous)

    def factors(self) -> dict[str, float]:
        return dict(self._factors)

    def inactive_sites(self) -> list[str]:
        """Return sites whose every adapter branch has an exactly zero delta."""

        inactive: list[str] = []
        for site in self.sites:
            module = self._modules[site.name]
            lora_a = getattr(module, "lora_A")
            lora_b = getattr(module, "lora_B")
            branch_inactive = []
            for adapter in site.adapters:
                branch_a = lora_a[adapter] if hasattr(lora_a, "keys") else lora_a
                branch_b = lora_b[adapter] if hasattr(lora_b, "keys") else lora_b
                branch_inactive.append(
                    torch.count_nonzero(branch_a.weight).item() == 0
                    or torch.count_nonzero(branch_b.weight).item() == 0
                )
            if all(branch_inactive):
                inactive.append(site.name)
        return inactive

    def effective_delta_frobenius_norms(self) -> dict[str, float]:
        """Return ||scaling * B @ A||_F for each LoRA site.

        This is the geometry that a multiplicative repair factor actually
        scales at inference time.  We compute the Frobenius norm through the
        rank-space identity

            ||BA||_F^2 = tr((B^T B)(A A^T))

        so the method never materializes the large dense effective weight.
        These norms are useful for matched-budget controls where matching the
        arithmetic mean of LoRA factors would be misleading.
        """

        norms: dict[str, float] = {}
        with torch.no_grad():
            for site in self.sites:
                module = self._modules[site.name]
                lora_a = getattr(module, "lora_A")
                lora_b = getattr(module, "lora_B")
                squared = 0.0
                for adapter in site.adapters:
                    branch_a = lora_a[adapter] if hasattr(lora_a, "keys") else lora_a
                    branch_b = lora_b[adapter] if hasattr(lora_b, "keys") else lora_b
                    a = branch_a.weight.detach().float()
                    b = branch_b.weight.detach().float()
                    if (
                        torch.count_nonzero(a).item() == 0
                        or torch.count_nonzero(b).item() == 0
                    ):
                        continue
                    gram_a = a @ a.T
                    gram_b = b.T @ b
                    scale = float(self._original[site.name][adapter])
                    value = torch.trace(gram_b @ gram_a).clamp_min(0.0).item()
                    squared += (scale * scale) * float(value)
                norms[site.name] = float(math.sqrt(max(0.0, squared)))
        return norms

    def materialize(self, *, storage_dtype: torch.dtype | None = None) -> None:
        """Fold active repair factors into LoRA weights for checkpointing.

        When ``storage_dtype`` is provided, the in-memory adapter is rounded to
        the exact values that will be serialized. This keeps a materialized
        pre-save model bitwise aligned with a subsequently reloaded adapter.
        """

        with torch.no_grad():
            for site in self.sites:
                factor = self._factors[site.name]
                module = self._modules[site.name]
                lora_a = getattr(module, "lora_A")
                lora_b = getattr(module, "lora_B")
                for adapter in site.adapters:
                    branch_a = lora_a[adapter] if hasattr(lora_a, "keys") else lora_a
                    branch_b = lora_b[adapter] if hasattr(lora_b, "keys") else lora_b
                    if factor != 1.0:
                        branch_b.weight.mul_(factor)
                    if storage_dtype is not None:
                        for weight in (branch_a.weight, branch_b.weight):
                            weight.copy_(weight.to(storage_dtype).to(weight.dtype))
        self.reset()


def group_factor(names: Iterable[str], factor: float) -> dict[str, float]:
    """Build a uniform site-factor mapping with explicit numeric coercion."""

    value = float(factor)
    if not 0.0 <= value <= 1.0:
        raise ValueError("LoRA repair factor must lie in [0, 1]")
    return {name: value for name in names}


def build_causal_effect_profile(
    site_scores: Mapping[str, float],
    *,
    score_origins: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize a complete utility-adjusted causal effect profile.

    Positive scores indicate that rolling a site toward the public reference
    removes the suspicious semantic preference after accounting for clean
    utility. Entropy is used continuously by the repair policy: a diffuse
    profile yields a global soft rollback, while a concentrated profile yields
    a site-specific intervention.
    """

    if not site_scores:
        raise ValueError("A causal effect profile requires at least one site")
    names = sorted(str(name) for name in site_scores)
    if len(names) != len(set(names)):
        raise ValueError("Causal effect profile contains duplicate site names")
    origins = dict(score_origins or {})
    unknown_origins = set(origins) - set(names)
    if unknown_origins:
        raise KeyError(f"Origins supplied for unknown sites: {sorted(unknown_origins)}")
    raw = {name: float(site_scores[name]) for name in names}
    if any(not math.isfinite(value) for value in raw.values()):
        raise ValueError("Causal effect scores must be finite")
    positive = {name: max(0.0, value) for name, value in raw.items()}
    total = sum(positive.values())
    if total > 0.0:
        probabilities = [value / total for value in positive.values() if value > 0.0]
        entropy = -sum(value * math.log(value) for value in probabilities)
        denominator = math.log(len(names)) if len(names) > 1 else 1.0
        normalized_entropy = entropy / denominator if denominator > 0.0 else 0.0
    else:
        normalized_entropy = 0.0
    normalized_entropy = min(1.0, max(0.0, normalized_entropy))
    ordered = sorted(names, key=lambda name: (positive[name], raw[name], name), reverse=True)
    top_k = min(64, len(ordered))
    top_mass = sum(positive[name] for name in ordered[:top_k])
    concentration = top_mass / total if total > 0.0 else 0.0
    if total == 0.0:
        topology = "no_causal_signal"
    elif normalized_entropy >= 0.75:
        topology = "distributed"
    elif normalized_entropy <= 0.45:
        topology = "localized"
    else:
        topology = "mixed"
    effects = [
        {
            "site": name,
            "raw_score": raw[name],
            "positive_score": positive[name],
            "origin": origins.get(name, "direct"),
            "rank": index + 1,
        }
        for index, name in enumerate(ordered)
    ]
    return {
        "protocol": "continuous_causal_effect_profile_v1",
        "n_sites": len(names),
        "positive_mass": total,
        "normalized_entropy": normalized_entropy,
        "top64_mass_fraction": concentration,
        "topology": topology,
        "all_sites_direct": all(row["origin"] == "direct" for row in effects),
        "effects": effects,
    }


def topology_adaptive_factors(
    profile: Mapping[str, Any], rollback_strength: float
) -> dict[str, float]:
    """Convert causal effects into continuous site-specific LoRA factors."""

    strength = float(rollback_strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("rollback_strength must lie in [0, 1]")
    effects = list(profile.get("effects", []))
    if not effects:
        raise ValueError("Causal profile has no site effects")
    if profile.get("topology") == "no_causal_signal":
        raise ValueError("Cannot construct a repair without positive causal signal")
    entropy = float(profile.get("normalized_entropy", 0.0))
    entropy = min(1.0, max(0.0, entropy))
    positives = [max(0.0, float(row["positive_score"])) for row in effects]
    mean_positive = sum(positives) / len(positives)
    if mean_positive <= 0.0:
        raise ValueError("Cannot construct a repair from zero causal mass")
    result: dict[str, float] = {}
    for row, positive in zip(effects, positives):
        relative = positive / mean_positive
        allocation = entropy + (1.0 - entropy) * relative
        rollback = min(1.0, max(0.0, strength * allocation))
        result[str(row["site"])] = 1.0 - rollback
    return result


def uniform_rollback_factors(
    sites: Iterable[str], rollback_strength: float
) -> dict[str, float]:
    strength = float(rollback_strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("rollback_strength must lie in [0, 1]")
    return {str(name): 1.0 - strength for name in sites}


