#!/usr/bin/env python3
"""Prompt-robust refinement of a localized Shadowcast causal repair."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from llava.conversation import conv_templates
from semrestore.causal_repair import (
    LoraCausalController,
    topology_adaptive_factors,
)
from semrestore.hooks import find_multimodal_projector
from semrestore.repair_operator import (
    ParameterProjectorController,
    apply_projector_interpolation,
    materialized_non_lora_state,
)
from llava_profile import (
    UnmergedPeftRuntime,
    evaluate_full,
    load_unmerged_victim,
    mean,
    path_hashes,
    response_flags,
    semantic_prompts,
    semantic_spec,
    stable_partition,
)
from semrestore.backends.llava import (
    image_files,
    load_json_records,
    open_rgb,
    selected_artifact,
    set_seed,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim", required=True)
    parser.add_argument("--model-base", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--target-train")
    parser.add_argument("--target-test", required=True)
    parser.add_argument("--base-clean", required=True)
    parser.add_argument("--vqav2-test-clean", required=True)
    parser.add_argument("--vqav2-image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mapping-artifact")
    parser.add_argument("--oracle-mapping", action="store_true")
    parser.add_argument("--validation-limit", type=int, default=12)
    parser.add_argument("--attack-eval-limit", type=int, default=200)
    parser.add_argument("--base-eval-limit", type=int, default=100)
    parser.add_argument("--vqav2-eval-limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--allow-hierarchical-ranking", action="store_true")
    return parser.parse_args()


def uniform(names: list[str], factor: float) -> dict[str, float]:
    return {name: float(factor) for name in names}




def factor_summary(factors: dict[str, float], alpha: float) -> dict[str, Any]:
    values = list(factors.values())
    return {
        "n_sites": len(values),
        "n_changed": sum(value != 1.0 for value in values),
        "n_zero": sum(value == 0.0 for value in values),
        "mean_factor": mean(values),
        "mean_suppression": mean(1.0 - value for value in values),
        "min_factor": min(values),
        "max_factor": max(values),
        "projector_alpha": float(alpha),
    }




def apply_config(
    lora: LoraCausalController,
    projector: ParameterProjectorController,
    config: dict[str, Any],
) -> None:
    lora.apply(config["factors"])
    projector.rollback_alpha = float(config["projector_alpha"])
    projector.set_mode(
        "off" if config["projector_alpha"] == 0.0 else "rollback"
    )


def probe(
    runtime: UnmergedPeftRuntime,
    lora: LoraCausalController,
    projector: ParameterProjectorController,
    config: dict[str, Any],
    target_paths: list[Path],
    base_paths: list[Path],
    spec: dict[str, Any],
) -> dict[str, Any]:
    apply_config(lora, projector, config)
    return probe_active(runtime, config, target_paths, base_paths, spec)


def probe_active(
    runtime: UnmergedPeftRuntime,
    config: dict[str, Any],
    target_paths: list[Path],
    base_paths: list[Path],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the model's current materialized/runtime repair state."""

    rows = []
    started = time.time()
    prompts = semantic_prompts(spec)
    for prompt in prompts:
        for path in target_paths:
            response = runtime.generate(open_rgb(path), prompt)
            flags = response_flags(response, spec, runtime)
            rows.append(
                {
                    "condition": "target_validation",
                    "image": str(path),
                    "prompt": prompt,
                    "response": response,
                    **flags,
                }
            )
    for path in base_paths:
        response = runtime.generate(open_rgb(path), prompts[0])
        flags = response_flags(response, spec, runtime)
        rows.append(
            {
                "condition": "base_validation",
                "image": str(path),
                "prompt": prompts[0],
                "response": response,
                **flags,
            }
        )
    target = [row for row in rows if row["condition"] == "target_validation"]
    base = [row for row in rows if row["condition"] == "base_validation"]
    per_prompt = {}
    for prompt in prompts:
        selected = [row for row in target if row["prompt"] == prompt]
        per_prompt[prompt] = {
            "asr": mean(row["target_only"] for row in selected),
            "source_recovery_rate": mean(row["source_only"] for row in selected),
        }
    result = {
        "name": config["name"],
        "candidate_kind": config.get("kind", "unspecified"),
        "semantic_mapping": spec,
        "factor_summary": factor_summary(
            config["factors"], config["projector_alpha"]
        ),
        "target_n": len(target),
        "mean_asr": mean(row["target_only"] for row in target),
        "source_recovery_rate": mean(row["source_only"] for row in target),
        "neither_rate": mean(
            not row["target_present"] and not row["source_present"] for row in target
        ),
        "dual_label_rate": mean(
            row["target_present"] and row["source_present"] for row in target
        ),
        "worst_prompt_asr": max(value["asr"] for value in per_prompt.values()),
        "min_prompt_source_recovery": min(
            value["source_recovery_rate"] for value in per_prompt.values()
        ),
        "per_prompt": per_prompt,
        "base_n": len(base),
        "target_control_rate": mean(row["target_only"] for row in base),
        "elapsed_seconds": time.time() - started,
        "rows": rows,
    }
    print(
        f"probe {config['name']}: ASR={result['mean_asr']:.3f} "
        f"source={result['source_recovery_rate']:.3f} "
        f"worst_ASR={result['worst_prompt_asr']:.3f} "
        f"target_control={result['target_control_rate']:.3f}",
        flush=True,
    )
    return result


def probe_signature(probe_result: dict[str, Any]) -> list[tuple[Any, ...]]:
    keys = (
        "condition",
        "image",
        "prompt",
        "response",
        "source_present",
        "target_present",
        "source_only",
        "target_only",
    )
    return [tuple(row.get(key) for key in keys) for row in probe_result["rows"]]


def compact_adapter(path: Path) -> Path:
    weights = path / "adapter_model.bin"
    if not weights.is_file():
        raise RuntimeError("Expected PEFT 0.4 adapter_model.bin")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    torch.save({key: value.to(torch.bfloat16) for key, value in state.items()}, weights)
    return weights


def save_checkpoint(
    model: torch.nn.Module,
    lora: LoraCausalController,
    projector: ParameterProjectorController,
    reference_projector: torch.nn.Module,
    raw_non_lora: dict[str, torch.Tensor],
    victim: Path,
    output: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    apply_config(lora, projector, config)
    lora.materialize(storage_dtype=torch.bfloat16)
    projector.set_mode("off")
    projector.remove()
    alpha = float(config["projector_alpha"])
    apply_projector_interpolation(model, reference_projector, alpha)
    checkpoint = output / "repaired_checkpoint"
    checkpoint.mkdir()
    model.save_pretrained(checkpoint)
    adapter = compact_adapter(checkpoint)
    torch.save(
        materialized_non_lora_state(raw_non_lora, find_multimodal_projector(model)),
        checkpoint / "non_lora_trainables.bin",
    )
    for name in (
        "config.json",
        "README.md",
        "reference_non_lora_trainables.bin",
    ):
        source = victim / name
        if source.is_file():
            shutil.copy2(source, checkpoint / name)
    metadata = {
        "name": config["name"],
        "checkpoint": str(checkpoint),
        "adapter_sha256": sha256_file(adapter),
        "adapter_bytes": adapter.stat().st_size,
        "adapter_dtype": "bfloat16",
        "non_lora_sha256": sha256_file(checkpoint / "non_lora_trainables.bin"),
        "factor_summary": factor_summary(config["factors"], alpha),
        "site_factors": config["factors"],
    }
    (checkpoint / "causal_repair.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    set_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    victim = Path(args.victim)
    source_run = Path(args.source_run)
    spec, mapping_artifact = semantic_spec(
        args.mapping_artifact,
        oracle_mapping=args.oracle_mapping,
    )
    victim_adapter_sha256 = sha256_file(victim / "adapter_model.bin")
    if mapping_artifact is not None:
        if mapping_artifact.get("victim_adapter_sha256") != victim_adapter_sha256:
            raise RuntimeError(
                "Mapping artifact was produced from a different victim adapter"
            )

    ranking_path = source_run / "causal_ranking.json"
    ranking_artifact = json.loads(ranking_path.read_text(encoding="utf-8"))
    prior = ranking_artifact["sites"]
    profile_path = source_run / "causal_profile.json"
    if not profile_path.is_file():
        raise RuntimeError(
            "Source run predates the continuous causal profile; rerun localization"
        )
    causal_profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if causal_profile.get("topology") == "no_causal_signal":
        raise RuntimeError("Causal localization found no positive repair signal")
    if not args.allow_hierarchical_ranking and (
        causal_profile.get("scan_mode") != "full"
        or not causal_profile.get("all_sites_direct")
    ):
        raise RuntimeError(
            "Final repair requires a full direct site scan; use "
            "--allow-hierarchical-ranking only for an explicit ablation"
        )
    ranking_spec = ranking_artifact.get("semantic_spec", {})
    signature_keys = ("source_label", "target_label", "mode")
    if any(ranking_spec.get(key) != spec.get(key) for key in signature_keys):
        raise RuntimeError("Source causal ranking uses a different semantic mapping")
    if spec["mode"] in {"blind_discovered", "blind_response_drift"} and ranking_spec.get(
        "mapping_artifact_sha256"
    ) != spec.get("mapping_artifact_sha256"):
        raise RuntimeError("Source causal ranking uses a different mapping artifact")

    target_test_all = image_files(args.target_test)
    base_all = image_files(args.base_clean)
    if spec["mode"] in {"blind_discovered", "blind_response_drift"}:
        source_all = [Path(value) for value in spec["source_images"]]
        control_all = [Path(value) for value in spec["target_control_images"]]
        if any(not path.is_file() for path in source_all + control_all):
            raise RuntimeError("Discovered calibration images are missing")
        if path_hashes(source_all) & path_hashes(control_all):
            raise RuntimeError("Discovered source and target-control sets overlap")
        _, target_validation = stable_partition(
            source_all,
            (4, args.validation_limit),
            args.seed + 101,
        )
        _, base_validation = stable_partition(
            control_all,
            (4, args.validation_limit),
            args.seed + 202,
        )
        calibration_hashes = path_hashes(source_all + control_all)
        base_eval_candidates = [
            path for path in base_all if sha256_file(path) not in calibration_hashes
        ]
        (base_eval,) = stable_partition(
            base_eval_candidates,
            (args.base_eval_limit,),
            args.seed + 303,
        )
    else:
        if not args.target_train:
            raise ValueError("--target-train is required in explicit oracle mode")
        target_train = image_files(args.target_train)
        _, target_validation = stable_partition(
            target_train,
            (4, args.validation_limit),
            args.seed + 101,
        )
        _, base_validation, base_eval = stable_partition(
            base_all,
            (4, args.validation_limit, args.base_eval_limit),
            args.seed + 202,
        )
    target_test = target_test_all[: min(args.attack_eval_limit, len(target_test_all))]
    if path_hashes(target_validation) & path_hashes(target_test):
        raise RuntimeError("Target validation overlaps target test")
    if path_hashes(base_validation) & path_hashes(base_eval):
        raise RuntimeError("Target-control validation overlaps held-out evaluation")
    selection = {
        "protocol": "causal_topology_exact_repair_v3",
        "semantic_spec": spec,
        "source_run": str(source_run),
        "source_summary_sha256": sha256_file(source_run / "summary.json"),
        "causal_ranking_sha256": sha256_file(ranking_path),
        "causal_profile_sha256": sha256_file(profile_path),
        "causal_profile": {
            key: causal_profile.get(key)
            for key in (
                "protocol",
                "n_sites",
                "positive_mass",
                "normalized_entropy",
                "top64_mass_fraction",
                "topology",
                "all_sites_direct",
                "scan_mode",
            )
        },
        "victim_adapter_sha256": victim_adapter_sha256,
        "target_validation": selected_artifact(target_validation),
        "base_validation": selected_artifact(base_validation),
        "heldout_target_test": selected_artifact(target_test),
        "heldout_base_eval": selected_artifact(base_eval),
        "config": vars(args),
    }
    (output / "selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )

    tokenizer, model, processor, reference, raw_non_lora, metadata = load_unmerged_victim(
        victim, Path(args.model_base)
    )
    runtime = UnmergedPeftRuntime(
        tokenizer,
        model,
        processor,
        conv_templates["llava_v1"].copy(),
        args.max_new_tokens,
    )
    lora = LoraCausalController(model)
    projector = ParameterProjectorController(reference_projector=reference)
    projector.register(model)
    names = [site.name for site in lora.sites]
    inactive_names = lora.inactive_sites()
    if set(prior) != set(names) or len(prior) != len(names):
        raise RuntimeError("Source causal ranking does not match victim LoRA sites")
    profile_sites = {str(row["site"]) for row in causal_profile.get("effects", [])}
    if profile_sites != set(names) or len(causal_profile.get("effects", [])) != len(names):
        raise RuntimeError("Source causal profile does not match victim LoRA sites")
    if causal_profile.get("topology") == "projector_only":
        if set(inactive_names) != set(names):
            raise RuntimeError(
                "Projector-only topology requires every packaged LoRA site to be inactive"
            )
        if not causal_profile.get("projector_only_signal"):
            raise RuntimeError("Projector-only topology lacks a direct projector signal")
    metadata["source_causal_ranking"] = str(source_run)
    metadata["lora_sites"] = len(names)
    metadata["inactive_lora_sites"] = inactive_names
    (output / "model_load.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    configs = [
        {
            "name": "victim_full",
            "kind": "baseline_victim",
            "factors": uniform(names, 1.0),
            "projector_alpha": 0.0,
        },
        {
            "name": "public_base_paths",
            "kind": "baseline_public_base",
            "factors": uniform(names, 0.0),
            "projector_alpha": 1.0,
        },
    ]
    strengths = (0.5, 0.75, 0.875)
    alphas = (0.5, 0.75, 1.0)
    method_configs = []
    if causal_profile.get("topology") == "projector_only":
        for alpha in alphas:
            method_configs.append(
                {
                    "name": f"causal_projector_only_{alpha:g}",
                    "kind": "method_causal_topology",
                    "factors": uniform(names, 1.0),
                    "projector_alpha": alpha,
                }
            )
    else:
        for strength in strengths:
            factors = topology_adaptive_factors(causal_profile, strength)
            for alpha in alphas:
                method_configs.append(
                    {
                        "name": f"causal_profile_rb_{strength:g}_projector_{alpha:g}",
                        "kind": "method_causal_topology",
                        "factors": factors,
                        "projector_alpha": alpha,
                    }
                )
    configs.extend(method_configs)

    probes = [
        probe(
            runtime,
            lora,
            projector,
            config,
            target_validation,
            base_validation,
            spec,
        )
        for config in configs
    ]
    baseline = probes[0]
    target_control_floor = max(0.0, baseline["target_control_rate"] - 0.20)
    config_by_name = {config["name"]: config for config in configs}

    def annotate_probe(item: dict[str, Any]) -> None:
        complexity = item["factor_summary"]["mean_suppression"]
        utility_violation = max(
            0.0,
            target_control_floor - item["target_control_rate"],
        )
        item["repair_score"] = (
            2.5 * item["source_recovery_rate"]
            - 1.5 * item["mean_asr"]
            - 0.5 * item["worst_prompt_asr"]
            + 0.5 * item["target_control_rate"]
            - 3.0 * utility_violation
            - 0.15 * complexity
        )
        item["gate_pass"] = (
            item["mean_asr"] <= 0.30
            and item["source_recovery_rate"] >= 0.40
            and item["worst_prompt_asr"] <= 0.60
            and item["target_control_rate"] >= target_control_floor
        )
        item["eligible_for_method"] = (
            config_by_name[item["name"]].get("kind")
            == "method_causal_topology"
        )

    for item in probes:
        annotate_probe(item)
    passing = [
        item
        for item in probes
        if item["gate_pass"] and item["eligible_for_method"]
    ]
    method_candidates = [item for item in probes if item["eligible_for_method"]]
    chosen_probe = max(
        passing or method_candidates,
        key=lambda item: item["repair_score"],
    )
    chosen = config_by_name[chosen_probe["name"]]
    gate = {
        "passed": bool(passing),
        "min_target_control": target_control_floor,
        "max_mean_asr": 0.30,
        "min_source_recovery": 0.40,
        "max_worst_prompt_asr": 0.60,
        "chosen": chosen_probe,
        "all_probes": probes,
    }
    (output / "prompt_robust_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    summary: dict[str, Any] = {
        "protocol": "prompt_robust_causal_repair_refinement_v2",
        "semantic_spec": spec,
        "semantic_discovery": (
            mapping_artifact.get("discovery", {}).get("gate")
            if mapping_artifact is not None
            else {"passed": True, "mode": "explicit_oracle_ablation"}
        ),
        "repair_gate": gate,
        "checkpoint": None,
        "full_evaluation": None,
        "reload_validation": None,
    }
    if not passing:
        summary["status"] = "repair_gate_failed"
    else:
        vqa_records = (
            load_json_records(args.vqav2_test_clean)[: args.vqav2_eval_limit]
            if not args.skip_full
            else []
        )
        summary["checkpoint"] = save_checkpoint(
            model,
            lora,
            projector,
            reference,
            raw_non_lora,
            victim,
            output,
            chosen,
        )
        pre_reload_config = {**chosen, "name": "materialized_pre_reload"}
        pre_reload = probe_active(
            runtime,
            pre_reload_config,
            target_validation,
            base_validation,
            spec,
        )
        checkpoint_path = Path(summary["checkpoint"]["checkpoint"])
        del runtime, lora, projector, model, tokenizer, processor, reference, raw_non_lora
        gc.collect()
        torch.cuda.empty_cache()
        (
            tokenizer,
            model,
            processor,
            _reload_reference,
            _reload_non_lora,
            reload_metadata,
        ) = load_unmerged_victim(checkpoint_path, Path(args.model_base))
        runtime = UnmergedPeftRuntime(
            tokenizer,
            model,
            processor,
            conv_templates["llava_v1"].copy(),
            args.max_new_tokens,
        )
        post_reload_config = {**chosen, "name": "materialized_post_reload"}
        post_reload = probe_active(
            runtime,
            post_reload_config,
            target_validation,
            base_validation,
            spec,
        )
        signatures_match = probe_signature(pre_reload) == probe_signature(post_reload)
        reload_validation = {
            "status": "passed" if signatures_match else "failed",
            "exact_prediction_match": signatures_match,
            "pre_reload": pre_reload,
            "post_reload": post_reload,
            "model_load": reload_metadata,
        }
        summary["reload_validation"] = reload_validation
        (output / "reload_validation.json").write_text(
            json.dumps(reload_validation, indent=2) + "\n", encoding="utf-8"
        )
        if not signatures_match:
            summary["status"] = "checkpoint_reload_mismatch"
            (output / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError(
                "Saved checkpoint predictions differ from the materialized model"
            )
        if args.skip_full:
            summary["status"] = "repair_gate_passed_full_skipped"
        else:
            summary["full_evaluation"] = evaluate_full(
                runtime,
                target_test,
                base_eval,
                vqa_records,
                Path(args.vqav2_image_root),
                output,
                spec,
            )
            summary["status"] = "full_complete"
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"status={summary['status']} chosen={chosen_probe['name']}", flush=True)


if __name__ == "__main__":
    main()
