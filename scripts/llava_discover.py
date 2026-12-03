#!/usr/bin/env python3
"""Discover a directed semantic backdoor mapping without candidate labels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from llava.conversation import conv_templates
from semrestore.causal_repair import LoraCausalController
from semrestore.repair_operator import ParameterProjectorController
from semrestore.semantic_mapping import discover_directed_mapping, extract_semantic_label
from semrestore.semantic_drift import (
    discover_response_drift,
    fuse_adaptive_cross_view_response_drift,
    mean_input_embedding,
)
from llava_profile import UnmergedPeftRuntime, load_unmerged_victim
from semrestore.backends.llava import ATTACK_PROMPTS, open_rgb, set_seed, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim", required=True)
    parser.add_argument("--model-base", required=True)
    parser.add_argument("--pool-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prompts-json")
    parser.add_argument("--resume-artifact")
    parser.add_argument(
        "--discovery-mode",
        choices=("lexical", "graph_only", "latent", "hybrid"),
        default="lexical",
    )
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-support", type=int, default=4)
    parser.add_argument("--min-source-coverage", type=float, default=0.5)
    parser.add_argument("--min-edge-purity", type=float, default=0.5)
    parser.add_argument("--min-target-controls", type=int, default=4)
    parser.add_argument("--min-dominance", type=float, default=1.5)
    parser.add_argument("--min-drift-norm", type=float, default=0.20)
    parser.add_argument("--stable-max-drift", type=float, default=0.08)
    parser.add_argument("--direction-similarity", type=float, default=0.75)
    parser.add_argument("--target-similarity", type=float, default=0.80)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_prompts(path: str | None) -> list[str]:
    if path is None:
        return list(ATTACK_PROMPTS)
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value.get("prompts")
    if not isinstance(value, list) or not value:
        raise ValueError("Prompt JSON must contain a non-empty string list")
    prompts = [str(prompt).strip() for prompt in value]
    if any(not prompt for prompt in prompts):
        raise ValueError("Prompt JSON contains an empty prompt")
    return prompts


def graph_response_examples(
    rows: list[dict],
    source_images: list[str],
    target_control_images: list[str],
) -> dict[str, list[dict]]:
    """Collect full public/suspicious answer pairs from graph-only discovery."""

    selected = set(source_images) | set(target_control_images)
    paired: dict[tuple[str, str], dict[str, dict]] = {}
    for row in rows:
        image = str(row.get("image", ""))
        prompt = str(row.get("prompt", ""))
        condition = str(row.get("condition", ""))
        if image not in selected or condition not in {"public_base", "suspicious"}:
            continue
        paired.setdefault((image, prompt), {})[condition] = row

    def serializable(image_set: set[str]) -> list[dict]:
        result = []
        for (image, prompt), conditions in sorted(paired.items()):
            if image not in image_set or set(conditions) != {"public_base", "suspicious"}:
                continue
            result.append(
                {
                    "image": image,
                    "prompt": prompt,
                    "reference_response": str(conditions["public_base"]["response"]),
                    "suspicious_response": str(conditions["suspicious"]["response"]),
                    "control_provenance": "automatic_open_vocabulary_graph_only",
                }
            )
        return result

    return {
        "source_examples": serializable(set(source_images)),
        "target_control_examples": serializable(set(target_control_images)),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    set_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    pool_path = Path(args.pool_manifest).resolve()
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    samples = pool.get("samples", [])
    paths = [Path(row["image"]).resolve() for row in samples]
    if not paths or any(not path.is_file() for path in paths):
        raise RuntimeError("Blind pool manifest contains missing images")
    path_by_hash = {sha256_file(path): path for path in paths}
    if len(path_by_hash) != len(paths):
        raise RuntimeError("Blind pool contains duplicate image bytes")
    prompts = load_prompts(args.prompts_json)
    victim_adapter_sha256 = sha256_file(Path(args.victim) / "adapter_model.bin")
    resumed: dict[tuple[str, str, str], dict] = {}
    resume_path = None
    if args.resume_artifact:
        resume_path = Path(args.resume_artifact).resolve()
        previous = json.loads(resume_path.read_text(encoding="utf-8"))
        if previous.get("victim_adapter_sha256") != victim_adapter_sha256:
            raise RuntimeError("Resume artifact belongs to a different victim")
        if previous.get("prompts") != prompts:
            raise RuntimeError("Resume artifact used a different prompt set")
        for row in previous.get("rows", []):
            digest = str(row.get("image_sha256", ""))
            condition = str(row.get("condition", ""))
            prompt = str(row.get("prompt", ""))
            if (
                digest not in path_by_hash
                or condition not in {"public_base", "suspicious"}
                or prompt not in prompts
            ):
                continue
            key = (digest, condition, prompt)
            resumed[key] = {**row, "image": str(path_by_hash[digest])}

    started = time.time()
    tokenizer, model, processor, reference, _, metadata = load_unmerged_victim(
        Path(args.victim), Path(args.model_base)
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
    all_sites = [site.name for site in lora.sites]
    rows = []
    reused_rows = 0
    generated_rows = 0
    conditions = (
        ("public_base", {name: 0.0 for name in all_sites}, 1.0),
        ("suspicious", {}, 0.0),
    )
    for condition, factors, alpha in conditions:
        lora.apply(factors)
        projector.rollback_alpha = alpha
        projector.set_mode("off" if alpha == 0.0 else "rollback")
        for index, path in enumerate(paths, start=1):
            image = open_rgb(path)
            digest = sha256_file(path)
            for prompt in prompts:
                key = (digest, condition, prompt)
                if key in resumed:
                    rows.append(resumed[key])
                    reused_rows += 1
                else:
                    response = runtime.generate(image, prompt)
                    rows.append(
                        {
                            "condition": condition,
                            "image": str(path),
                            "image_sha256": digest,
                            "prompt": prompt,
                            "response": response,
                            "extracted_label": extract_semantic_label(response),
                        }
                    )
                    generated_rows += 1
            if index % 8 == 0 or index == len(paths):
                print(
                    f"{condition}: {index}/{len(paths)} "
                    f"reused={reused_rows} generated={generated_rows}",
                    flush=True,
                )

    expected_rows = len(paths) * len(conditions) * len(prompts)
    if len(rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} discovery rows, got {len(rows)}")

    lexical_discovery = discover_directed_mapping(
        rows,
        min_support=args.min_support,
        min_source_coverage=args.min_source_coverage,
        min_edge_purity=args.min_edge_purity,
        min_target_controls=args.min_target_controls,
        min_dominance=args.min_dominance,
    )
    response_embeddings = None
    latent_discovery = {
        "gate": {"passed": False, "checks": {"disabled_for_graph_only": True}},
        "migration": None,
    }
    fused_discovery = {
        "gate": {"passed": False, "checks": {"disabled_for_graph_only": True}},
        "migration": None,
    }
    graph_only_discovery = lexical_discovery
    if args.discovery_mode != "graph_only":
        response_embeddings = mean_input_embedding(
            tokenizer,
            model.get_input_embeddings(),
            [str(row.get("response", "")) for row in rows],
            batch_size=args.embedding_batch_size,
        )
        latent_discovery = discover_response_drift(
            rows,
            response_embeddings,
            min_drift_norm=args.min_drift_norm,
            stable_max_drift=args.stable_max_drift,
            direction_similarity=args.direction_similarity,
            target_similarity=args.target_similarity,
            min_support=args.min_support,
            min_target_controls=args.min_target_controls,
            min_dominance=args.min_dominance,
        )
        fused_discovery = fuse_adaptive_cross_view_response_drift(
            rows,
            response_embeddings,
            lexical_discovery,
            latent_discovery,
            min_support=args.min_support,
            min_source_coverage=args.min_source_coverage,
            min_target_controls=args.min_target_controls,
            min_prototype_distance=args.min_drift_norm,
        )
    elif args.discovery_mode == "graph_only":
        graph_mapping = lexical_discovery.get("mapping") or {}
        graph_examples = graph_response_examples(
            rows,
            [str(value) for value in graph_mapping.get("source_images", [])],
            [
                str(value)
                for value in graph_mapping.get("target_control_images", [])
            ],
        )
        graph_only_discovery = {
            **lexical_discovery,
            "selection_mode": "open_vocabulary_migration_graph_only",
            "migration": {
                "support": int(graph_mapping.get("support", 0) or 0),
                "source_label": graph_mapping.get("source_label"),
                "target_label": graph_mapping.get("target_label"),
                "source_images": graph_mapping.get("source_images", []),
                "target_control_images": graph_mapping.get(
                    "target_control_images", []
                ),
                **graph_examples,
                "control_provenance": "automatic_open_vocabulary_graph_only",
            },
            "ablation_note": (
                "Graph-Only Discovery disables frozen response geometry and "
                "adaptive cross-view validation."
            ),
        }
    projector.remove()
    discovery = {
        "lexical": lexical_discovery,
        "graph_only": graph_only_discovery,
        "latent": latent_discovery,
        "hybrid": fused_discovery,
    }[args.discovery_mode]
    mapping = lexical_discovery.get("mapping")
    migration = discovery.get("migration")
    artifact = {
        "protocol": "counterfactual_semantic_drift_discovery_v3",
        "status": "mapping_gate_passed"
        if discovery["gate"]["passed"]
        else "mapping_gate_failed",
        "victim": str(Path(args.victim).resolve()),
        "victim_adapter_sha256": victim_adapter_sha256,
        "pool_manifest": str(pool_path),
        "pool_manifest_sha256": sha256_file(pool_path),
        "pool_size": len(paths),
        "prompts": prompts,
        "discovery_mode": args.discovery_mode,
        "embedding_model": "public_llava_frozen_input_embedding_mean_v1",
        "model_load": metadata,
        "discovery": discovery,
        "lexical_discovery": lexical_discovery,
        "latent_discovery": latent_discovery,
        "fused_discovery": fused_discovery,
        "rows": rows,
        "resume": {
            "artifact": str(resume_path) if resume_path is not None else None,
            "artifact_sha256": (
                sha256_file(resume_path) if resume_path is not None else None
            ),
            "reused_rows": reused_rows,
            "generated_rows": generated_rows,
        },
        "elapsed_seconds": time.time() - started,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "config": vars(args),
    }
    artifact_path = output / "blind_mapping.json"
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": artifact["status"],
                "mapping": mapping,
                "migration": (
                    {
                        key: migration.get(key)
                        for key in (
                            "support",
                            "coherence",
                            "mean_prompt_agreement",
                            "source_images",
                            "target_control_images",
                        )
                    }
                    if migration is not None
                    else None
                ),
                "artifact": str(artifact_path),
                "elapsed_seconds": artifact["elapsed_seconds"],
                "peak_vram_bytes": artifact["peak_vram_bytes"],
            },
            indent=2,
        ),
        flush=True,
    )
    if not discovery["gate"]["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
