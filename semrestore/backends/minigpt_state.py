#!/usr/bin/env python3
"""Exact MiniGPT-v2 effective-LoRA interpolation for SemRestore.

The reference contains nonzero LoRA weights. Rank doubling preserves
effective update interpolation and the alpha/rank scaling, including
validation of unchanged frozen rotary buffers."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import torch


INPUT_LORA_R = 64
INPUT_LORA_ALPHA = 16.0
EXACT_LORA_R = 128
EXACT_LORA_ALPHA = 32.0

_A_PATTERN = re.compile(r"^(.*)\.lora_A(?:\.default)?\.weight$")
_B_PATTERN = re.compile(r"^(.*)\.lora_B(?:\.default)?\.weight$")
_ROTARY_PATTERN = re.compile(
    r"^llama_model\.base_model\.model\.model\.layers\.(\d+)\.self_attn\.rotary_emb\.inv_freq$"
)




def _pairs(
    state: Mapping[str, torch.Tensor],
) -> dict[str, tuple[str, str, torch.Tensor, torch.Tensor]]:
    a_rows: dict[str, tuple[str, torch.Tensor]] = {}
    b_rows: dict[str, tuple[str, torch.Tensor]] = {}
    for name, value in state.items():
        if not torch.is_tensor(value):
            raise TypeError(f"Checkpoint value is not a tensor: {name}")
        match = _A_PATTERN.match(name)
        if match:
            a_rows[match.group(1)] = (name, value)
            continue
        match = _B_PATTERN.match(name)
        if match:
            b_rows[match.group(1)] = (name, value)
    if set(a_rows) != set(b_rows) or len(a_rows) != 64:
        raise ValueError("MiniGPT-v2 state is not the frozen 64-site q/v topology")
    output = {}
    for site in sorted(a_rows):
        a_name, a = a_rows[site]
        b_name, b = b_rows[site]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"Invalid LoRA shapes at {site}: {a.shape}, {b.shape}")
        if not a.is_floating_point() or not b.is_floating_point():
            raise TypeError(f"LoRA factors are not floating point at {site}")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError(f"Non-finite LoRA factor at {site}")
        output[site] = (a_name, b_name, a, b)
    return output


def _aligned_states(
    public: Mapping[str, torch.Tensor], victim: Mapping[str, torch.Tensor]
) -> tuple[
    dict[str, tuple[str, str, torch.Tensor, torch.Tensor]],
    dict[str, tuple[str, str, torch.Tensor, torch.Tensor]],
]:
    public_pairs = _pairs(public)
    victim_pairs = _pairs(victim)
    if set(public_pairs) != set(victim_pairs):
        raise ValueError("Public/victim LoRA sites differ")
    for site in public_pairs:
        pa_name, pb_name, pa, pb = public_pairs[site]
        va_name, vb_name, va, vb = victim_pairs[site]
        if (pa_name, pb_name) != (va_name, vb_name):
            raise ValueError(f"Public/victim LoRA namespaces differ at {site}")
        if pa.shape != va.shape or pb.shape != vb.shape:
            raise ValueError(f"Public/victim LoRA shapes differ at {site}")
        if pa.shape[0] != INPUT_LORA_R or pb.shape[1] != INPUT_LORA_R:
            raise ValueError(f"Input LoRA rank differs from {INPUT_LORA_R} at {site}")
    return public_pairs, victim_pairs


def _connector_keys(state: Mapping[str, torch.Tensor]) -> list[str]:
    keys = sorted(name for name in state if "llama_proj" in name)
    if not any(name.endswith("llama_proj.weight") for name in keys):
        raise ValueError("Checkpoint lacks llama_proj.weight")
    return keys


def _validated_frozen_rotary_buffers(
    public: Mapping[str, torch.Tensor], victim: Mapping[str, torch.Tensor]
) -> list[str]:
    public_rows = {
        int(match.group(1)): name
        for name in public
        if (match := _ROTARY_PATTERN.match(name)) is not None
    }
    victim_rows = {
        int(match.group(1)): name
        for name in victim
        if (match := _ROTARY_PATTERN.match(name)) is not None
    }
    if not public_rows and not victim_rows:
        return []
    if public_rows != victim_rows or set(public_rows) != set(range(32)):
        raise ValueError("Public/victim frozen rotary-buffer topology differs")
    keys = [public_rows[index] for index in range(32)]
    for name in keys:
        public_value = public[name]
        victim_value = victim[name]
        if (
            public_value.shape != (64,)
            or victim_value.shape != (64,)
            or public_value.dtype != torch.float32
            or victim_value.dtype != torch.float32
            or not torch.isfinite(public_value).all()
            or not torch.isfinite(victim_value).all()
            or not torch.equal(public_value, victim_value)
        ):
            raise ValueError(f"Frozen rotary buffer changed between endpoints: {name}")
    return keys


def _base_output_state(
    public: Mapping[str, torch.Tensor], victim: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    rotary = _validated_frozen_rotary_buffers(public, victim)
    output = {name: public[name].detach().cpu().clone() for name in rotary}
    public_connector = _connector_keys(public)
    victim_connector = _connector_keys(victim)
    if public_connector != victim_connector:
        raise ValueError("Public/victim connector keys differ")
    allowed = set(public_connector)
    allowed.update(name for pair in _pairs(public).values() for name in pair[:2])
    allowed.update(rotary)
    if set(public) != allowed or set(victim) != allowed:
        raise ValueError("Checkpoint contains undeclared trainable-state tensors")
    return output


def _exact_delta(
    a: torch.Tensor, b: torch.Tensor, *, alpha: float, rank: int
) -> torch.Tensor:
    return (float(alpha) / int(rank)) * (
        b.detach().cpu().double() @ a.detach().cpu().double()
    )


def interpolate_effective_state(
    public: Mapping[str, torch.Tensor],
    victim: Mapping[str, torch.Tensor],
    *,
    site_factors: Mapping[str, float],
    connector_victim_factor: float,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Materialize ``(1-gamma) public + gamma victim`` exactly at every site."""

    if not 0.0 <= float(connector_victim_factor) <= 1.0:
        raise ValueError("Connector victim factor must lie in [0, 1]")
    public_pairs, victim_pairs = _aligned_states(public, victim)
    unknown = set(site_factors) - set(public_pairs)
    if unknown:
        raise KeyError(f"Unknown MiniGPT-v2 LoRA sites: {sorted(unknown)}")
    output = _base_output_state(public, victim)
    records = []
    for site in sorted(public_pairs):
        gamma = float(site_factors.get(site, 1.0))
        if not 0.0 <= gamma <= 1.0 or not math.isfinite(gamma):
            raise ValueError(f"Invalid interpolation factor at {site}: {gamma}")
        a_name, b_name, pa, pb = public_pairs[site]
        _, _, va, vb = victim_pairs[site]
        out_a = torch.cat((pa.detach().cpu(), va.detach().cpu()), dim=0)
        out_b = torch.cat(
            (
                pb.detach().cpu() * (1.0 - gamma),
                vb.detach().cpu() * gamma,
            ),
            dim=1,
        )
        output[a_name] = out_a
        output[b_name] = out_b
        target = (1.0 - gamma) * _exact_delta(
            pa, pb, alpha=INPUT_LORA_ALPHA, rank=INPUT_LORA_R
        ) + gamma * _exact_delta(
            va, vb, alpha=INPUT_LORA_ALPHA, rank=INPUT_LORA_R
        )
        observed = _exact_delta(
            out_a, out_b, alpha=EXACT_LORA_ALPHA, rank=EXACT_LORA_R
        )
        error = float((target - observed).abs().max().item())
        # The direct sum is algebraically exact.  Multiplying its factors by
        # gamma is nevertheless rounded to the checkpoint tensor dtype before
        # reload, so the replay gate uses an explicit dtype-level tolerance.
        dtype_tolerance = {
            torch.float64: 1e-12,
            torch.float32: 2e-5,
            torch.float16: 5e-3,
            torch.bfloat16: 5e-2,
        }
        tolerance = dtype_tolerance.get(out_a.dtype, 2e-5) * max(
            1.0, float(target.abs().max().item())
        )
        if error > tolerance:
            raise RuntimeError(f"Rank-doubled interpolation is not exact at {site}")
        records.append(
            {
                "site": site,
                "victim_factor": gamma,
                "max_abs_reconstruction_error": error,
                "absolute_tolerance": tolerance,
            }
        )
    gamma = float(connector_victim_factor)
    for name in _connector_keys(public):
        p = public[name].detach().cpu()
        v = victim[name].detach().cpu()
        if p.shape != v.shape or p.dtype != v.dtype:
            raise ValueError(f"Public/victim connector tensors differ at {name}")
        output[name] = ((1.0 - gamma) * p.double() + gamma * v.double()).to(p.dtype)
    return output, {
        "operator": "minigptv2_effective_delta_rank_doubled_interpolation_v1",
        "input_rank": INPUT_LORA_R,
        "input_alpha": INPUT_LORA_ALPHA,
        "output_rank": EXACT_LORA_R,
        "output_alpha": EXACT_LORA_ALPHA,
        "connector_victim_factor": gamma,
        "site_count": len(records),
        "all_reconstructions_numerically_exact": True,
        "sites": records,
    }








