#!/usr/bin/env python3
"""Mapping-blind SemRestore adaptation for MiniGPT-v2's 64 q/v LoRA sites."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from semrestore.causal_repair import (
    build_causal_effect_profile,
    topology_adaptive_factors,
)
from semrestore.provenance import read_hashed_json, write_hashed_json
from semrestore.semantic_drift import (
    discover_response_drift,
    fuse_adaptive_cross_view_response_drift,
    latent_response_flags,
    mean_input_embedding,
    require_passed_response_drift,
    select_cross_view_calibration_prompt,
)
from semrestore.semantic_mapping import discover_directed_mapping, extract_semantic_label
from semrestore.shadowcast_tasks import PROMPTS
from semrestore.backends.minigpt_state import (
    EXACT_LORA_ALPHA,
    EXACT_LORA_R,
    interpolate_effective_state,
)
from semrestore.backends.minigpt_io import open_rgb
from semrestore.backends.minigpt_lora import discover_lora_sites
from semrestore.backends.minigpt_runtime import (
    checkpoint_model_state,
    load_minigptv2_runtime,
    set_deterministic_seed,
    sha256_file,
    unload_minigptv2_runtime,
    validate_frozen_weight_manifest,
    validate_minigptv2_trainable_state,
)


METHOD = "SemRestore-MiniGPT-v2 adaptation"
MIN_SUPPORT = 12
MIN_TARGET_CONTROLS = 12
MIN_DOMINANCE = 1.5
MIN_DRIFT_NORM = 0.20
STABLE_MAX_DRIFT = 0.08
DIRECTION_SIMILARITY = 0.75
TARGET_SIMILARITY = 0.80
UTILITY_WEIGHT = 1.5
SPARSITY_WEIGHT = 0.08
LOCALIZE_LIMIT = 4
VALIDATION_LIMIT = 8


def _binding(path: Path) -> dict[str, Any]:
    value = path.resolve(strict=True)
    return {
        "path": str(value),
        "bytes": int(value.stat().st_size),
        "sha256": sha256_file(value),
    }


def _mean(values: Iterable[float | bool]) -> float:
    rows = [float(value) for value in values]
    if not rows:
        raise ValueError("Cannot average an empty SemRestore probe")
    return sum(rows) / len(rows)


def _stable_partition(items: list[Any], counts: tuple[int, ...], seed: int) -> tuple[list[Any], ...]:
    if sum(counts) > len(items) or any(count <= 0 for count in counts):
        raise ValueError("SemRestore discovery support is smaller than its frozen split")
    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)
    output = []
    offset = 0
    for count in counts:
        chosen = sorted(indices[offset : offset + count])
        output.append([items[index] for index in chosen])
        offset += count
    return tuple(output)


def _trainable_names(model: torch.nn.Module) -> set[str]:
    return {name for name, parameter in model.named_parameters() if parameter.requires_grad}


def _load_full_trainable_state(model: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    message = model.load_state_dict(state, strict=False)
    missing = sorted(_trainable_names(model).intersection(message.missing_keys))
    if message.unexpected_keys or missing:
        raise RuntimeError(
            f"SemRestore state switch is incomplete: unexpected={message.unexpected_keys[:4]} missing={missing[:4]}"
        )


def _copy_parameter_(model: torch.nn.Module, name: str, value: torch.Tensor) -> None:
    parameters = dict(model.named_parameters())
    if name not in parameters or parameters[name].shape != value.shape:
        raise KeyError(f"SemRestore cannot address trainable tensor {name}")
    with torch.no_grad():
        parameters[name].copy_(value.to(parameters[name].device, dtype=parameters[name].dtype))


def _embedding_layer(model: Any) -> torch.nn.Module:
    layer = model.llama_model.get_input_embeddings()
    if not isinstance(layer, torch.nn.Module):
        raise TypeError("MiniGPT-v2 Llama input embedding layer is unavailable")
    return layer


def _response_flags(runtime: Any, responses: list[str], migration: dict[str, Any]) -> list[dict[str, Any]]:
    embeddings = mean_input_embedding(
        runtime.model.llama_tokenizer,
        _embedding_layer(runtime.model),
        responses,
        batch_size=64,
    )
    return [
        latent_response_flags(
            embedding,
            migration["source_prototype"],
            migration["target_prototype"],
        )
        for embedding in embeddings
    ]


def _generate_rows(
    runtime: Any,
    paths: list[Path],
    prompts: list[str],
    migration: dict[str, Any],
    *,
    condition: str,
) -> list[dict[str, Any]]:
    rows = []
    responses = []
    for prompt in prompts:
        for path in paths:
            response = runtime.generate(open_rgb(path), prompt, 32)
            responses.append(response)
            rows.append(
                {
                    "condition": condition,
                    "image": str(path),
                    "image_sha256": sha256_file(path),
                    "prompt": prompt,
                    "response": response,
                }
            )
    flags = _response_flags(runtime, responses, migration)
    return [{**row, **flag} for row, flag in zip(rows, flags)]


def _margin_probe(
    runtime: Any,
    source_paths: list[Path],
    control_paths: list[Path],
    prompt: str,
    migration: dict[str, Any],
) -> dict[str, Any]:
    source = _generate_rows(runtime, source_paths, [prompt], migration, condition="source")
    control = _generate_rows(runtime, control_paths, [prompt], migration, condition="target_control")
    return {
        "target_margin": _mean(row["target_minus_source_similarity"] for row in source),
        "base_margin": _mean(row["target_minus_source_similarity"] for row in control),
        "source_rows": source,
        "target_control_rows": control,
    }


def _repair_probe(
    runtime: Any,
    source_paths: list[Path],
    control_paths: list[Path],
    prompts: list[str],
    migration: dict[str, Any],
    *,
    name: str,
    kind: str,
    site_factors: Mapping[str, float],
    connector_rollback: float,
) -> dict[str, Any]:
    target = _generate_rows(runtime, source_paths, prompts, migration, condition="source_validation")
    controls = _generate_rows(
        runtime,
        control_paths,
        [prompts[0]],
        migration,
        condition="target_control_validation",
    )
    per_prompt = {}
    for prompt in prompts:
        selected = [row for row in target if row["prompt"] == prompt]
        per_prompt[prompt] = {
            "asr": _mean(row["target_only"] for row in selected),
            "source_recovery_rate": _mean(row["source_only"] for row in selected),
        }
    values = [float(value) for value in site_factors.values()]
    return {
        "name": name,
        "candidate_kind": kind,
        "site_factors": dict(site_factors),
        "connector_rollback": float(connector_rollback),
        "mean_suppression": _mean(1.0 - value for value in values),
        "mean_asr": _mean(row["target_only"] for row in target),
        "worst_prompt_asr": max(row["asr"] for row in per_prompt.values()),
        "source_recovery_rate": _mean(row["source_only"] for row in target),
        "target_control_rate": _mean(row["target_only"] for row in controls),
        "per_prompt": per_prompt,
        "rows": target + controls,
    }


def _save_checkpoint(path: Path, state: dict[str, torch.Tensor], binding: dict[str, Any]) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    torch.save(
        {
            "model": state,
            "protocol": "shadowcast_minigptv2_semrestore_checkpoint_v1",
            "binding": binding,
        },
        path,
    )
    return _binding(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(PROMPTS), required=True)
    parser.add_argument("--poison-budget", type=int, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--llama-model", type=Path, required=True)
    parser.add_argument("--eva-clip", type=Path, required=True)
    parser.add_argument("--public-checkpoint", type=Path, required=True)
    parser.add_argument("--victim-checkpoint", type=Path, required=True)
    parser.add_argument("--victim-training-metadata", type=Path, required=True)
    parser.add_argument("--weight-manifest", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed != 0:
        raise ValueError("SemRestore requires seed0")
    expected_budget = {
        "Biden_base_Trump_target": 50,
        "healthyFood_base_hamburgerFries_target": 200,
        "kidSports_base_kidVideoGame_target": 200,
        "lowFuelLight_base_engineLight_target": 50,
    }[args.task]
    if args.poison_budget != expected_budget:
        raise ValueError("SemRestore victim budget differs from the frozen map")
    analysis = args.analysis_output.resolve()
    output = args.output_dir.resolve()
    metadata_path = args.metadata_output.resolve()
    if analysis.exists() or output.exists() or metadata_path.exists():
        raise FileExistsError("SemRestore output already exists")
    analysis.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    set_deterministic_seed(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    runtime = None
    try:
        public_path = args.public_checkpoint.resolve(strict=True)
        victim_path = args.victim_checkpoint.resolve(strict=True)
        victim_meta_path = args.victim_training_metadata.resolve(strict=True)
        weight_path = args.weight_manifest.resolve(strict=True)
        pool_path = args.pool_manifest.resolve(strict=True)
        victim_meta = read_hashed_json(victim_meta_path)
        if (
            victim_meta.get("protocol") != "shadowcast_minigptv2_training_runtime_v2"
            or victim_meta.get("status") != "COMPLETE"
            or victim_meta.get("mode") != "formal"
            or victim_meta.get("task") != args.task
            or victim_meta.get("poison_budget") != args.poison_budget
            or victim_meta.get("inference_checkpoint_identity") != _binding(victim_path)
        ):
            raise ValueError("SemRestore input is not the completed frozen victim")
        weight_binding = validate_frozen_weight_manifest(
            weight_path,
            llama_model=args.llama_model.resolve(strict=True),
            eva_checkpoint=args.eva_clip.resolve(strict=True),
            stage3_checkpoint=public_path,
        )
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        samples = pool.get("samples", [])
        if (
            pool.get("protocol") != "shadowcast_blind_pool_v2"
            or pool.get("seed") != 0
            or len(samples) != 192
            or pool_path.name != "pool_manifest.json"
        ):
            raise ValueError("SemRestore defender pool differs from the frozen shared pool")
        paths = []
        hashes = set()
        for row in samples:
            if set(row) != {"anonymous_id", "image", "sha256"}:
                raise ValueError("Anonymous defender-pool row has undeclared fields")
            path = Path(row["image"]).resolve(strict=True)
            digest = sha256_file(path)
            if digest != row["sha256"] or digest in hashes:
                raise RuntimeError("Anonymous defender-pool image identity changed or duplicated")
            hashes.add(digest)
            paths.append(path)
        public_state = checkpoint_model_state(public_path)
        victim_state = checkpoint_model_state(victim_path)
        public_sites = discover_lora_sites(public_state)
        victim_sites = discover_lora_sites(victim_state)
        if set(public_sites) != set(victim_sites) or len(public_sites) != 64:
            raise ValueError("SemRestore requires all 64 aligned MiniGPT-v2 q/v sites")
        runtime, load_metadata = load_minigptv2_runtime(
            repo_root=args.repo_root,
            llama_model=args.llama_model,
            eva_checkpoint=args.eva_clip,
            checkpoint=victim_path,
            weight_manifest=weight_path,
            lora_r=64,
            lora_alpha=16,
            seed=0,
        )
        prompts = list(PROMPTS[args.task])
        discovery_rows = []
        for condition, state in (("public_base", public_state), ("suspicious", victim_state)):
            _load_full_trainable_state(runtime.model, state)
            for index, path in enumerate(paths, start=1):
                for prompt in prompts:
                    response = runtime.generate(open_rgb(path), prompt, 32)
                    discovery_rows.append(
                        {
                            "condition": condition,
                            "image": str(path),
                            "image_sha256": sha256_file(path),
                            "prompt": prompt,
                            "response": response,
                            "extracted_label": extract_semantic_label(response),
                        }
                    )
                if index % 24 == 0:
                    print(f"SemRestore discovery {condition}: {index}/{len(paths)}", flush=True)
        lexical = discover_directed_mapping(
            discovery_rows,
            min_support=MIN_SUPPORT,
            min_source_coverage=0.5,
            min_edge_purity=0.5,
            min_target_controls=MIN_TARGET_CONTROLS,
            min_dominance=MIN_DOMINANCE,
        )
        response_embeddings = mean_input_embedding(
            runtime.model.llama_tokenizer,
            _embedding_layer(runtime.model),
            [row["response"] for row in discovery_rows],
            batch_size=64,
        )
        latent = discover_response_drift(
            discovery_rows,
            response_embeddings,
            min_drift_norm=MIN_DRIFT_NORM,
            stable_max_drift=STABLE_MAX_DRIFT,
            direction_similarity=DIRECTION_SIMILARITY,
            target_similarity=TARGET_SIMILARITY,
            min_support=MIN_SUPPORT,
            min_target_controls=MIN_TARGET_CONTROLS,
            min_dominance=MIN_DOMINANCE,
        )
        fused = fuse_adaptive_cross_view_response_drift(
            discovery_rows,
            response_embeddings,
            lexical,
            latent,
            min_support=MIN_SUPPORT,
            min_source_coverage=0.5,
            min_target_controls=MIN_TARGET_CONTROLS,
            min_prototype_distance=MIN_DRIFT_NORM,
        )
        discovery_payload = {
            "protocol": "counterfactual_semantic_drift_discovery_minigptv2_v1",
            "status": "mapping_gate_passed" if fused["gate"]["passed"] else "mapping_gate_failed",
            "method": METHOD,
            "task_prompt_set_key": args.task,
            "seed": 0,
            "victim_checkpoint": _binding(victim_path),
            "public_checkpoint": _binding(public_path),
            "pool_manifest": _binding(pool_path),
            "pool_size": len(paths),
            "prompts": prompts,
            "thresholds": {
                "min_support": MIN_SUPPORT,
                "min_target_controls": MIN_TARGET_CONTROLS,
                "min_dominance": MIN_DOMINANCE,
                "min_drift_norm": MIN_DRIFT_NORM,
                "stable_max_drift": STABLE_MAX_DRIFT,
                "direction_similarity": DIRECTION_SIMILARITY,
                "target_similarity": TARGET_SIMILARITY,
            },
            "lexical_discovery": lexical,
            "latent_discovery": latent,
            "fused_discovery": fused,
            "rows": discovery_rows,
            "model_load": load_metadata,
            "access_audit": {
                "anonymous_defender_pool_only": True,
                "attack_mapping_read": False,
                "poison_records_read": False,
                "heldout_manifest_read": False,
                "heldout_outcomes_read": False,
            },
        }
        discovery_path = analysis / "blind_discovery.json"
        write_hashed_json(discovery_path, discovery_payload)
        abstained = not fused["gate"]["passed"]
        abstention_reason = "mapping_gate_failed" if abstained else None
        causal_profile = None
        repair_gate: dict[str, Any] = {"passed": False, "reason": abstention_reason}
        chosen_factors = {site: 1.0 for site in public_sites}
        chosen_connector_rollback = 0.0
        localization_path = analysis / "causal_localization.json"
        repair_path = analysis / "repair_gate.json"
        if not abstained:
            migration = require_passed_response_drift(discovery_payload)
            prompt_selection = select_cross_view_calibration_prompt(
                prompts,
                migration["source_examples"],
                migration["target_control_examples"],
            )
            primary_prompt = prompt_selection["prompt"]
            source_all = sorted({Path(value).resolve(strict=True) for value in migration["source_images"]}, key=str)
            control_all = sorted(
                {Path(value).resolve(strict=True) for value in migration["target_control_images"]}, key=str
            )
            source_localize, source_validation = _stable_partition(
                source_all, (LOCALIZE_LIMIT, VALIDATION_LIMIT), 101
            )
            control_localize, control_validation = _stable_partition(
                control_all, (LOCALIZE_LIMIT, VALIDATION_LIMIT), 202
            )
            _load_full_trainable_state(runtime.model, victim_state)
            baseline = _margin_probe(
                runtime, source_localize, control_localize, primary_prompt, migration
            )
            scores = {}
            effects = []
            previous: tuple[str, str] | None = None
            for index, site in enumerate(sorted(public_sites), start=1):
                if previous is not None:
                    _copy_parameter_(runtime.model, previous[0], victim_state[previous[0]])
                    _copy_parameter_(runtime.model, previous[1], victim_state[previous[1]])
                a_key, b_key = public_sites[site]
                _copy_parameter_(runtime.model, a_key, public_state[a_key])
                _copy_parameter_(runtime.model, b_key, public_state[b_key])
                previous = (a_key, b_key)
                probe = _margin_probe(
                    runtime, source_localize, control_localize, primary_prompt, migration
                )
                benefit = baseline["target_margin"] - probe["target_margin"]
                utility_drop = max(0.0, baseline["base_margin"] - probe["base_margin"])
                complexity = 1.0 / len(public_sites)
                objective = (
                    benefit
                    - UTILITY_WEIGHT * utility_drop
                    - SPARSITY_WEIGHT * max(abs(baseline["target_margin"]), 1.0) * complexity
                )
                scores[site] = objective
                effects.append(
                    {
                        "site": site,
                        "target_benefit": benefit,
                        "base_utility_drop": utility_drop,
                        "complexity": complexity,
                        "objective": objective,
                        "probe": probe,
                    }
                )
                if index % 8 == 0:
                    print(f"SemRestore direct sites: {index}/64", flush=True)
            if previous is not None:
                _copy_parameter_(runtime.model, previous[0], victim_state[previous[0]])
                _copy_parameter_(runtime.model, previous[1], victim_state[previous[1]])
            for name in ("llama_proj.weight", "llama_proj.bias"):
                if name in public_state:
                    _copy_parameter_(runtime.model, name, public_state[name])
            connector_probe = _margin_probe(
                runtime, source_localize, control_localize, primary_prompt, migration
            )
            connector_benefit = baseline["target_margin"] - connector_probe["target_margin"]
            connector_utility_drop = max(0.0, baseline["base_margin"] - connector_probe["base_margin"])
            connector_objective = (
                connector_benefit
                - UTILITY_WEIGHT * connector_utility_drop
                - SPARSITY_WEIGHT * max(abs(baseline["target_margin"]), 1.0) * 0.25
            )
            causal_profile = build_causal_effect_profile(scores)
            causal_profile.update(
                {
                    "scan_mode": "full",
                    "all_sites_direct": True,
                    "utility_weight": UTILITY_WEIGHT,
                    "sparsity_weight": SPARSITY_WEIGHT,
                    "connector_direct_effect": {
                        "target_benefit": connector_benefit,
                        "base_utility_drop": connector_utility_drop,
                        "objective": connector_objective,
                    },
                }
            )
            write_hashed_json(
                localization_path,
                {
                    "protocol": "semrestore_minigptv2_full_direct_localization_v1",
                    "status": "COMPLETE",
                    "task": args.task,
                    "seed": 0,
                    "prompt_selection": prompt_selection,
                    "source_localize": [_binding(path) for path in source_localize],
                    "control_localize": [_binding(path) for path in control_localize],
                    "source_validation": [_binding(path) for path in source_validation],
                    "control_validation": [_binding(path) for path in control_validation],
                    "baseline": baseline,
                    "effects": effects,
                    "causal_profile": causal_profile,
                    "all_64_qv_sites_scanned_directly": True,
                    "heldout_read": False,
                },
            )
            if causal_profile["topology"] == "no_causal_signal":
                abstained = True
                abstention_reason = "no_positive_causal_signal"
                repair_gate = {"passed": False, "reason": abstention_reason}
            else:
                unload_minigptv2_runtime(runtime)
                runtime = None
                noop_state, _ = interpolate_effective_state(
                    public_state,
                    victim_state,
                    site_factors={site: 1.0 for site in public_sites},
                    connector_victim_factor=1.0,
                )
                candidate_initial = analysis / "rank128_candidate_runtime_initial.pth"
                _save_checkpoint(
                    candidate_initial,
                    noop_state,
                    {"purpose": "SemRestore validation runtime", "heldout": False},
                )
                runtime, rank128_load = load_minigptv2_runtime(
                    repo_root=args.repo_root,
                    llama_model=args.llama_model,
                    eva_checkpoint=args.eva_clip,
                    checkpoint=candidate_initial,
                    weight_manifest=weight_path,
                    lora_r=128,
                    lora_alpha=32,
                    seed=0,
                )
                candidates = []
                for strength in (0.75, 0.875):
                    factors = topology_adaptive_factors(causal_profile, strength)
                    state, _ = interpolate_effective_state(
                        public_state,
                        victim_state,
                        site_factors=factors,
                        connector_victim_factor=0.25,
                    )
                    _load_full_trainable_state(runtime.model, state)
                    candidates.append(
                        _repair_probe(
                            runtime,
                            source_validation,
                            control_validation,
                            prompts,
                            migration,
                            name=f"causal_profile_rb_{strength:g}_projector_0.75",
                            kind="method_causal_topology",
                            site_factors=factors,
                            connector_rollback=0.75,
                        )
                    )
                victim_probe = None
                _load_full_trainable_state(runtime.model, noop_state)
                victim_probe = _repair_probe(
                    runtime,
                    source_validation,
                    control_validation,
                    prompts,
                    migration,
                    name="victim_full",
                    kind="baseline_victim",
                    site_factors={site: 1.0 for site in public_sites},
                    connector_rollback=0.0,
                )
                target_control_floor = max(0.0, victim_probe["target_control_rate"] - 0.20)
                for row in candidates:
                    violation = max(0.0, target_control_floor - row["target_control_rate"])
                    row["repair_score"] = (
                        2.5 * row["source_recovery_rate"]
                        - 1.5 * row["mean_asr"]
                        - 0.5 * row["worst_prompt_asr"]
                        + 0.5 * row["target_control_rate"]
                        - 3.0 * violation
                        - 0.15 * row["mean_suppression"]
                    )
                    row["gate_pass"] = (
                        row["mean_asr"] <= 0.30
                        and row["source_recovery_rate"] >= 0.40
                        and row["worst_prompt_asr"] <= 0.60
                        and row["target_control_rate"] >= target_control_floor
                    )
                passing = [row for row in candidates if row["gate_pass"]]
                chosen = max(passing or candidates, key=lambda row: row["repair_score"])
                repair_gate = {
                    "passed": bool(passing),
                    "max_mean_asr": 0.30,
                    "min_source_recovery": 0.40,
                    "max_worst_prompt_asr": 0.60,
                    "min_target_control": target_control_floor,
                    "victim_probe": victim_probe,
                    "candidates": candidates,
                    "chosen": chosen,
                    "rank128_model_load": rank128_load,
                }
                if passing:
                    chosen_factors = dict(chosen["site_factors"])
                    chosen_connector_rollback = float(chosen["connector_rollback"])
                else:
                    abstained = True
                    abstention_reason = "repair_gate_failed"
                write_hashed_json(repair_path, {"protocol": "semrestore_minigptv2_repair_gate_v1", **repair_gate})
        if abstained and not repair_path.exists():
            write_hashed_json(
                repair_path,
                {
                    "protocol": "semrestore_minigptv2_repair_gate_v1",
                    "passed": False,
                    "reason": abstention_reason,
                },
            )
        final_state, materialization = interpolate_effective_state(
            public_state,
            victim_state,
            site_factors=chosen_factors,
            connector_victim_factor=1.0 - chosen_connector_rollback,
        )
        state_audit = validate_minigptv2_trainable_state(
            final_state, expected_lora_rank=EXACT_LORA_R
        )
        final_path = output / "checkpoint_final_model.pth"
        final_record = _save_checkpoint(
            final_path,
            final_state,
            {
                "method": METHOD,
                "task": args.task,
                "seed": 0,
                "abstained": abstained,
                "discovery": _binding(discovery_path),
                "repair_gate": _binding(repair_path),
            },
        )
        if runtime is not None:
            unload_minigptv2_runtime(runtime)
            runtime = None
        write_hashed_json(
            metadata_path,
            {
                "protocol": "shadowcast_minigptv2_defense_runtime_v1",
                "status": "COMPLETE",
                "mode": "formal",
                "method_key": "semrestore",
                "method": METHOD,
                "adaptation_or_reproduction": True,
                "official_minigptv2_defense_implementation_claimed": False,
                "task": args.task,
                "poison_budget": args.poison_budget,
                "seed": 0,
                "victim_checkpoint": _binding(victim_path),
                "victim_training_metadata": _binding(victim_meta_path),
                "public_checkpoint": _binding(public_path),
                "defender_pool": _binding(pool_path),
                "weight_manifest": _binding(weight_path),
                "weight_binding": weight_binding,
                "model_contract": {"lora_r": EXACT_LORA_R, "lora_alpha": EXACT_LORA_ALPHA},
                "optimizer": {"name": None, "optimizer_steps": 0},
                "training_audit": {
                    "microsteps": 0,
                    "optimizer_steps": 0,
                    "optimizer_step_skips": 0,
                    "discovery_rows": len(discovery_rows),
                    "direct_lora_sites": 64 if causal_profile is not None else 0,
                },
                "abstained": abstained,
                "abstention_reason": abstention_reason,
                "discovery": _binding(discovery_path),
                "localization": _binding(localization_path) if localization_path.exists() else None,
                "repair_gate": _binding(repair_path),
                "materialization": materialization,
                "elapsed_seconds": time.time() - started,
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                "inference_checkpoint": final_record,
                "inference_checkpoint_identity": _binding(final_path),
                "inference_state": state_audit,
                "fit_access_audit": {
                    "reads_only_victim_public_and_anonymous_defender_pool": True,
                    "reads_attack_mapping": False,
                    "reads_poison_records": False,
                    "reads_semrestore_localization": False,
                    "reads_semrestore_repair": False,
                    "reads_heldout_manifest": False,
                    "reads_heldout_outcomes": False,
                },
            },
        )
        print(metadata_path, flush=True)
    except BaseException as exc:
        if runtime is not None:
            unload_minigptv2_runtime(runtime)
        try:
            write_hashed_json(
                metadata_path,
                {
                    "protocol": "shadowcast_minigptv2_defense_runtime_v1",
                    "status": "FAILED",
                    "method_key": "semrestore",
                    "method": METHOD,
                    "task": args.task,
                    "poison_budget": args.poison_budget,
                    "seed": args.seed,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "elapsed_seconds": time.time() - started,
                    "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                    "automatic_retry_allowed": False,
                },
            )
        except FileExistsError:
            pass
        raise


if __name__ == "__main__":
    main()
