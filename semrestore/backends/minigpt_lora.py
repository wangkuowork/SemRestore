#!/usr/bin/env python3
"""Exact MiniGPT-v2 LoRA interpolation primitives.

The public MiniGPT-v2 stage-3 checkpoint already contains non-zero LoRA
weights.  Consequently, a public/victim interpolation cannot be represented
by scaling only the victim adapter.  This module constructs an exact
rank-doubled adapter whose effective delta is the requested convex blend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


LORA_SUFFIX_PAIRS = (
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
)


@dataclass(frozen=True)
class MaterializedLora:
    a: torch.Tensor
    b: torch.Tensor
    rank: int
    alpha: float
    scaling: float
    max_abs_error: float


def _check_gamma(gamma: float) -> None:
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")


def effective_delta(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("LoRA A and B tensors must both be matrices")
    if b.shape[1] != a.shape[0]:
        raise ValueError(f"LoRA inner ranks differ: A={a.shape}, B={b.shape}")
    rank = a.shape[0]
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    return (float(alpha) / rank) * (b @ a)


def materialize_rank_doubled(
    public_a: torch.Tensor,
    public_b: torch.Tensor,
    victim_a: torch.Tensor,
    victim_b: torch.Tensor,
    *,
    gamma: float,
    public_alpha: float,
    victim_alpha: float,
    output_alpha: float | None = None,
) -> MaterializedLora:
    """Return an adapter exactly representing a public/victim delta blend."""

    _check_gamma(gamma)
    if public_a.device != public_b.device or victim_a.device != victim_b.device:
        raise ValueError("Each A/B pair must share a device")
    if public_a.device != victim_a.device:
        raise ValueError("Public and victim tensors must share a device")
    if public_a.dtype != public_b.dtype or victim_a.dtype != victim_b.dtype:
        raise ValueError("Each A/B pair must share a dtype")
    if public_a.dtype != victim_a.dtype:
        raise ValueError("Public and victim tensors must share a dtype")
    if public_a.ndim != 2 or victim_a.ndim != 2:
        raise ValueError("LoRA tensors must be matrices")
    if public_a.shape[1] != victim_a.shape[1]:
        raise ValueError("Public and victim input dimensions differ")
    if public_b.shape[0] != victim_b.shape[0]:
        raise ValueError("Public and victim output dimensions differ")
    if public_b.shape[1] != public_a.shape[0]:
        raise ValueError("Public LoRA A/B ranks differ")
    if victim_b.shape[1] != victim_a.shape[0]:
        raise ValueError("Victim LoRA A/B ranks differ")

    output_rank = public_a.shape[0] + victim_a.shape[0]
    if output_alpha is None:
        public_scaling = float(public_alpha) / public_a.shape[0]
        victim_scaling = float(victim_alpha) / victim_a.shape[0]
        if abs(public_scaling - victim_scaling) > 1e-12:
            raise ValueError(
                "Public/victim LoRA scaling differs; provide an explicit output_alpha"
            )
        output_alpha = public_scaling * output_rank
    output_scaling = float(output_alpha) / output_rank
    if output_scaling == 0:
        raise ValueError("The output LoRA scaling must be non-zero")

    public_coefficient = (
        (1.0 - gamma)
        * (float(public_alpha) / public_a.shape[0])
        / output_scaling
    )
    victim_coefficient = (
        gamma
        * (float(victim_alpha) / victim_a.shape[0])
        / output_scaling
    )
    output_a = torch.cat((public_a, victim_a), dim=0).contiguous()
    output_b = torch.cat(
        (public_b * public_coefficient, victim_b * victim_coefficient), dim=1
    ).contiguous()

    expected = (1.0 - gamma) * effective_delta(
        public_a, public_b, public_alpha
    ) + gamma * effective_delta(victim_a, victim_b, victim_alpha)
    actual = effective_delta(output_a, output_b, output_alpha)
    error = float((actual.float() - expected.float()).abs().max().item())
    tolerance_by_dtype = {
        torch.float64: 1e-12,
        torch.float32: 2e-6,
        torch.float16: 5e-3,
        torch.bfloat16: 5e-2,
    }
    tolerance = tolerance_by_dtype.get(output_a.dtype, 2e-6)
    if error > tolerance:
        raise RuntimeError(
            f"Rank-doubled materialization is not numerically exact: {error}"
        )
    return MaterializedLora(
        a=output_a,
        b=output_b,
        rank=output_rank,
        alpha=float(output_alpha),
        scaling=output_scaling,
        max_abs_error=error,
    )


def discover_lora_sites(state: Mapping[str, torch.Tensor]) -> dict[str, tuple[str, str]]:
    sites: dict[str, tuple[str, str]] = {}
    for key in state:
        for a_suffix, b_suffix in LORA_SUFFIX_PAIRS:
            if not key.endswith(a_suffix):
                continue
            prefix = key[: -len(a_suffix)]
            b_key = prefix + b_suffix
            if b_key not in state:
                raise KeyError(f"Missing LoRA B tensor for site {prefix}")
            if prefix in sites:
                raise KeyError(f"Ambiguous duplicate LoRA site {prefix}")
            sites[prefix] = (key, b_key)
    orphan_b = []
    for key in state:
        for _, b_suffix in LORA_SUFFIX_PAIRS:
            if key.endswith(b_suffix) and key[: -len(b_suffix)] not in sites:
                orphan_b.append(key)
    if orphan_b:
        raise KeyError(f"Orphan LoRA B tensors: {orphan_b[:4]}")
    return dict(sorted(sites.items()))


def materialize_lora_state(
    public_state: Mapping[str, torch.Tensor],
    victim_state: Mapping[str, torch.Tensor],
    *,
    gamma: float,
    public_alpha: float,
    victim_alpha: float,
    expected_sites: int = 64,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Materialize all matching q/v LoRA sites and return auditable metadata."""

    public_sites = discover_lora_sites(public_state)
    victim_sites = discover_lora_sites(victim_state)
    if set(public_sites) != set(victim_sites):
        missing = sorted(set(public_sites) - set(victim_sites))
        extra = sorted(set(victim_sites) - set(public_sites))
        raise ValueError(f"LoRA site mismatch: missing={missing[:4]} extra={extra[:4]}")
    if len(public_sites) != expected_sites:
        raise ValueError(
            f"Expected {expected_sites} MiniGPT-v2 q/v sites, found {len(public_sites)}"
        )

    output: dict[str, torch.Tensor] = {}
    errors: dict[str, float] = {}
    output_rank = None
    output_alpha = None
    for site, (public_a_key, public_b_key) in public_sites.items():
        victim_a_key, victim_b_key = victim_sites[site]
        result = materialize_rank_doubled(
            public_state[public_a_key],
            public_state[public_b_key],
            victim_state[victim_a_key],
            victim_state[victim_b_key],
            gamma=gamma,
            public_alpha=public_alpha,
            victim_alpha=victim_alpha,
        )
        output[public_a_key] = result.a
        output[public_b_key] = result.b
        errors[site] = result.max_abs_error
        output_rank = result.rank
        output_alpha = result.alpha
    metadata: dict[str, object] = {
        "formula": "(1-gamma) * B_public A_public + gamma * B_victim A_victim",
        "gamma": gamma,
        "site_count": len(public_sites),
        "sites": list(public_sites),
        "output_rank": output_rank,
        "output_alpha": output_alpha,
        "max_abs_error": max(errors.values(), default=0.0),
    }
    return output, metadata


def interpolate_connector(
    public: torch.Tensor, victim: torch.Tensor, gamma: float
) -> torch.Tensor:
    _check_gamma(gamma)
    if public.shape != victim.shape:
        raise ValueError("Connector tensor shapes differ")
    if public.dtype != victim.dtype or public.device != victim.device:
        raise ValueError("Connector tensors must share dtype and device")
    return ((1.0 - gamma) * public + gamma * victim).contiguous()
