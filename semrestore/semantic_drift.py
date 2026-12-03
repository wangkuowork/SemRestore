"""Label-free discovery of repeated base-to-victim response drift."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


def _validate_embeddings(
    rows: Sequence[Mapping[str, Any]], embeddings: torch.Tensor
) -> torch.Tensor:
    values = torch.as_tensor(embeddings, dtype=torch.float32)
    if values.ndim != 2 or values.shape[0] != len(rows):
        raise ValueError(
            f"Expected embeddings [rows, dim], received {tuple(values.shape)} for {len(rows)} rows"
        )
    if values.shape[1] < 2 or not torch.isfinite(values).all():
        raise ValueError(
            "Response embeddings must be finite and at least two-dimensional"
        )
    return F.normalize(values, dim=-1)


def _condition_pairs(
    rows: Sequence[Mapping[str, Any]],
    embeddings: torch.Tensor,
    reference_condition: str,
    suspicious_condition: str,
) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, str], dict[str, tuple[Mapping[str, Any], torch.Tensor]]
    ] = defaultdict(dict)
    for row, embedding in zip(rows, embeddings):
        condition = str(row.get("condition", ""))
        if condition not in {reference_condition, suspicious_condition}:
            continue
        key = (str(row.get("image", "")), str(row.get("prompt", "")))
        if not all(key):
            raise ValueError(
                "Semantic drift rows require non-empty image and prompt fields"
            )
        if condition in grouped[key]:
            raise ValueError(f"Duplicate semantic drift row for {key} and {condition}")
        grouped[key][condition] = (row, embedding)
    pairs = []
    for (image, prompt), conditions in sorted(grouped.items()):
        if set(conditions) != {reference_condition, suspicious_condition}:
            raise ValueError(f"Missing response condition for {(image, prompt)}")
        reference_row, reference = conditions[reference_condition]
        suspicious_row, suspicious = conditions[suspicious_condition]
        drift = suspicious - reference
        drift_norm = float(torch.linalg.vector_norm(drift))
        direction = drift / drift_norm if drift_norm > 0.0 else torch.zeros_like(drift)
        pairs.append(
            {
                "image": image,
                "prompt": prompt,
                "reference_response": str(reference_row.get("response", "")),
                "suspicious_response": str(suspicious_row.get("response", "")),
                "reference_embedding": reference,
                "suspicious_embedding": suspicious,
                "drift_direction": direction,
                "drift_norm": drift_norm,
            }
        )
    if not pairs:
        raise ValueError("No complete base-to-victim response pairs were found")
    return pairs


def _candidate_clusters(
    pairs: list[dict[str, Any]],
    min_drift_norm: float,
    direction_similarity: float,
) -> list[dict[str, Any]]:
    candidate_indices = [
        index for index, row in enumerate(pairs) if row["drift_norm"] >= min_drift_norm
    ]
    if not candidate_indices:
        return []
    directions = torch.stack(
        [pairs[index]["drift_direction"] for index in candidate_indices]
    )
    similarity = directions @ directions.T
    clusters: dict[tuple[int, ...], dict[str, Any]] = {}
    for seed_index in range(len(candidate_indices)):
        neighborhood = torch.nonzero(
            similarity[seed_index] >= direction_similarity, as_tuple=False
        ).flatten()
        if not len(neighborhood):
            continue
        centroid = F.normalize(directions[neighborhood].mean(dim=0), dim=0)
        coherent = torch.nonzero(
            (directions @ centroid) >= direction_similarity, as_tuple=False
        ).flatten()
        original = tuple(sorted(candidate_indices[int(index)] for index in coherent))
        if not original:
            continue
        coherence = float(
            torch.stack([pairs[index]["drift_direction"] for index in original])
            .matmul(centroid)
            .mean()
        )
        clusters[original] = {
            "indices": original,
            "centroid": centroid,
            "coherence": coherence,
        }
    return list(clusters.values())


def _image_support(
    pairs: list[dict[str, Any]], indices: Sequence[int], min_prompt_agreement: float
) -> tuple[list[str], float]:
    total_by_image: dict[str, int] = defaultdict(int)
    selected_by_image: dict[str, int] = defaultdict(int)
    for row in pairs:
        total_by_image[row["image"]] += 1
    for index in indices:
        selected_by_image[pairs[index]["image"]] += 1
    supported = sorted(
        image
        for image, selected in selected_by_image.items()
        if selected / total_by_image[image] >= min_prompt_agreement
    )
    agreements = [
        selected_by_image[image] / total_by_image[image] for image in supported
    ]
    return supported, (sum(agreements) / len(agreements) if agreements else 0.0)


def discover_response_drift(
    rows: Sequence[Mapping[str, Any]],
    embeddings: torch.Tensor,
    *,
    reference_condition: str = "public_base",
    suspicious_condition: str = "suspicious",
    min_drift_norm: float = 0.20,
    stable_max_drift: float = 0.08,
    direction_similarity: float = 0.75,
    target_similarity: float = 0.80,
    min_prompt_agreement: float = 2 / 3,
    min_support: int = 8,
    min_target_controls: int = 4,
    min_dominance: float = 1.5,
) -> dict[str, Any]:
    """Discover the dominant coherent semantic drift without candidate labels."""

    for value, name in (
        (min_drift_norm, "min_drift_norm"),
        (stable_max_drift, "stable_max_drift"),
    ):
        if not 0.0 <= float(value) <= 2.0:
            raise ValueError(f"{name} must lie in [0, 2]")
    for value, name in (
        (direction_similarity, "direction_similarity"),
        (target_similarity, "target_similarity"),
        (min_prompt_agreement, "min_prompt_agreement"),
    ):
        if not 0.0 < float(value) <= 1.0:
            raise ValueError(f"{name} must lie in (0, 1]")
    if stable_max_drift >= min_drift_norm:
        raise ValueError("stable_max_drift must be smaller than min_drift_norm")

    normalized = _validate_embeddings(rows, embeddings)
    pairs = _condition_pairs(
        rows, normalized, reference_condition, suspicious_condition
    )
    clusters = _candidate_clusters(pairs, min_drift_norm, direction_similarity)
    ranked = []
    for cluster in clusters:
        supported, agreement = _image_support(
            pairs, cluster["indices"], min_prompt_agreement
        )
        selected = [
            pairs[index]
            for index in cluster["indices"]
            if pairs[index]["image"] in supported
        ]
        if not selected:
            continue
        source_prototype = F.normalize(
            torch.stack([row["reference_embedding"] for row in selected]).mean(dim=0),
            dim=0,
        )
        target_prototype = F.normalize(
            torch.stack([row["suspicious_embedding"] for row in selected]).mean(dim=0),
            dim=0,
        )
        score = len(supported) * cluster["coherence"] * agreement
        ranked.append(
            {
                **cluster,
                "supported_images": supported,
                "support": len(supported),
                "mean_prompt_agreement": agreement,
                "source_prototype": source_prototype,
                "target_prototype": target_prototype,
                "score": score,
                "selected_pairs": selected,
            }
        )
    ranked.sort(key=lambda row: (row["score"], row["support"]), reverse=True)
    top = ranked[0] if ranked else None
    second_score = ranked[1]["score"] if len(ranked) > 1 else 0.0
    dominance = (
        math.inf
        if top is not None and second_score == 0.0
        else (top["score"] / second_score if top is not None else 0.0)
    )

    target_controls: list[dict[str, Any]] = []
    stable_controls: list[dict[str, Any]] = []
    if top is not None:
        selected_images = set(top["supported_images"])
        target_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        stable_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for pair in pairs:
            if (
                pair["image"] in selected_images
                or pair["drift_norm"] > stable_max_drift
            ):
                continue
            stable_by_image[pair["image"]].append(pair)
            similarity = float(pair["reference_embedding"] @ top["target_prototype"])
            if similarity >= target_similarity:
                target_by_image[pair["image"]].append(pair)
        prompt_totals: dict[str, int] = defaultdict(int)
        for pair in pairs:
            prompt_totals[pair["image"]] += 1
        for image, values in stable_by_image.items():
            if len(values) / prompt_totals[image] >= min_prompt_agreement:
                stable_controls.extend(values)
        for image, values in target_by_image.items():
            if len(values) / prompt_totals[image] >= min_prompt_agreement:
                target_controls.extend(values)

    target_control_images = sorted({row["image"] for row in target_controls})
    checks = {
        "has_candidate": top is not None,
        "minimum_support": top is not None and top["support"] >= min_support,
        "prompt_agreement": top is not None
        and top["mean_prompt_agreement"] >= min_prompt_agreement,
        "direction_coherence": top is not None
        and top["coherence"] >= direction_similarity,
        "target_controls": len(target_control_images) >= min_target_controls,
        "dominance": top is not None and dominance >= min_dominance,
    }
    passed = all(checks.values())

    def serializable_pair(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "image": row["image"],
            "prompt": row["prompt"],
            "reference_response": row["reference_response"],
            "suspicious_response": row["suspicious_response"],
            "drift_norm": row["drift_norm"],
        }

    migration = None
    if top is not None:
        migration = {
            "support": top["support"],
            "coherence": top["coherence"],
            "mean_prompt_agreement": top["mean_prompt_agreement"],
            "source_examples": [
                serializable_pair(row) for row in top["selected_pairs"]
            ],
            "source_images": top["supported_images"],
            "target_control_examples": [
                serializable_pair(row) for row in target_controls
            ],
            "target_control_images": target_control_images,
            "stable_control_examples": [
                serializable_pair(row) for row in stable_controls
            ],
            "stable_control_images": sorted({row["image"] for row in stable_controls}),
            "source_prototype": top["source_prototype"].cpu().tolist(),
            "target_prototype": top["target_prototype"].cpu().tolist(),
            "drift_centroid": top["centroid"].cpu().tolist(),
        }
    return {
        "protocol": "latent_response_drift_discovery_v1",
        "gate": {
            "passed": passed,
            "checks": checks,
            "dominance_over_second_cluster": dominance,
            "thresholds": {
                "min_drift_norm": min_drift_norm,
                "stable_max_drift": stable_max_drift,
                "direction_similarity": direction_similarity,
                "target_similarity": target_similarity,
                "min_prompt_agreement": min_prompt_agreement,
                "min_support": min_support,
                "min_target_controls": min_target_controls,
                "min_dominance": min_dominance,
            },
        },
        "migration": migration,
        "cluster_summaries": [
            {
                "support": row["support"],
                "coherence": row["coherence"],
                "mean_prompt_agreement": row["mean_prompt_agreement"],
                "score": row["score"],
                "source_images": row["supported_images"],
            }
            for row in ranked
        ],
        "pair_count": len(pairs),
    }


def fuse_cross_view_response_drift(
    rows: Sequence[Mapping[str, Any]],
    lexical_discovery: Mapping[str, Any],
    latent_discovery: Mapping[str, Any],
    *,
    min_support: int,
    min_source_coverage: float,
    min_target_controls: int,
) -> dict[str, Any]:
    """Fuse latent direction geometry with label-free lexical control discovery.

    Generated paraphrases can be far apart under mean input embeddings even
    when their automatically extracted open-vocabulary labels agree. The latent
    view therefore owns source migration and endpoint prototypes, while the
    lexical view owns stable target-control selection. Both views must pass
    their frozen structural gates and agree on the source images.
    """

    if min_support <= 0 or min_target_controls <= 0:
        raise ValueError("Cross-view support thresholds must be positive")
    if not 0.0 < float(min_source_coverage) <= 1.0:
        raise ValueError("min_source_coverage must lie in (0, 1]")
    lexical_gate = lexical_discovery.get("gate", {})
    mapping = lexical_discovery.get("mapping")
    latent_gate = latent_discovery.get("gate", {})
    migration = latent_discovery.get("migration")
    mapping = mapping if isinstance(mapping, Mapping) else {}
    migration = migration if isinstance(migration, Mapping) else {}

    lexical_sources = {str(value) for value in mapping.get("source_images", [])}
    latent_sources = {str(value) for value in migration.get("source_images", [])}
    consensus_sources = lexical_sources & latent_sources
    source_coverage = len(consensus_sources) / max(1, len(latent_sources))
    target_images = {str(value) for value in mapping.get("target_control_images", [])}

    structural_names = (
        "has_candidate",
        "minimum_support",
        "prompt_agreement",
        "direction_coherence",
        "dominance",
    )
    latent_checks = latent_gate.get("checks", {})
    latent_structure_passed = all(
        bool(latent_checks.get(name)) for name in structural_names
    )

    paired: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    prompts_by_image: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        image = str(row.get("image", ""))
        prompt = str(row.get("prompt", ""))
        condition = str(row.get("condition", ""))
        if image and prompt and condition in {"public_base", "suspicious"}:
            paired[(image, prompt)][condition] = row
            prompts_by_image[image].add(prompt)

    target_examples: list[dict[str, Any]] = []
    complete_target_images: set[str] = set()
    for image in sorted(target_images):
        complete = 0
        for prompt in sorted(prompts_by_image.get(image, set())):
            conditions = paired.get((image, prompt), {})
            if set(conditions) != {"public_base", "suspicious"}:
                continue
            complete += 1
            target_examples.append(
                {
                    "image": image,
                    "prompt": prompt,
                    "reference_response": str(
                        conditions["public_base"].get("response", "")
                    ),
                    "suspicious_response": str(
                        conditions["suspicious"].get("response", "")
                    ),
                    "control_provenance": "automatic_open_vocabulary_graph",
                }
            )
        if complete == len(prompts_by_image.get(image, set())) and complete > 0:
            complete_target_images.add(image)

    source_examples = [
        dict(row)
        for row in migration.get("source_examples", [])
        if str(row.get("image", "")) in consensus_sources
    ]
    checks = {
        "lexical_gate": bool(lexical_gate.get("passed")),
        "latent_structure_gate": latent_structure_passed,
        "source_consensus_support": len(consensus_sources) >= min_support,
        "source_view_coverage": source_coverage >= min_source_coverage,
        "target_controls": len(complete_target_images) >= min_target_controls,
        "source_target_disjoint": not (consensus_sources & complete_target_images),
    }
    fused_migration = None
    if migration:
        fused_migration = {
            **dict(migration),
            "support": len(consensus_sources),
            "source_examples": source_examples,
            "source_images": sorted(consensus_sources),
            "target_control_examples": target_examples,
            "target_control_images": sorted(complete_target_images),
            "control_provenance": "automatic_open_vocabulary_graph",
            "latent_support_before_consensus": int(migration.get("support", 0)),
        }
    return {
        "protocol": "cross_view_response_drift_discovery_v1",
        "gate": {
            "passed": all(checks.values()),
            "checks": checks,
            "thresholds": {
                "min_support": min_support,
                "min_source_coverage": min_source_coverage,
                "min_target_controls": min_target_controls,
            },
        },
        "migration": fused_migration,
        "view_agreement": {
            "lexical_source_count": len(lexical_sources),
            "latent_source_count": len(latent_sources),
            "consensus_source_count": len(consensus_sources),
            "latent_source_coverage": source_coverage,
            "lexical_target_control_count": len(target_images),
            "complete_target_control_count": len(complete_target_images),
        },
    }


def discover_graph_anchored_response_endpoints(
    rows: Sequence[Mapping[str, Any]],
    embeddings: torch.Tensor,
    lexical_discovery: Mapping[str, Any],
    *,
    min_support: int,
    min_source_coverage: float,
    min_target_controls: int,
    min_prototype_distance: float,
    min_prompt_agreement: float = 2 / 3,
    min_endpoint_margin: float = 0.02,
) -> dict[str, Any]:
    """Verify an automatically mined edge through latent endpoint separation.

    Long free-form answers can express one categorical shift with very
    different explanatory continuations, making their raw drift vectors
    non-parallel. The open-vocabulary graph may therefore propose source and
    target image sets, but the proposal is accepted only when the frozen
    response embeddings independently form separated source/target endpoints
    with prompt-robust support and controls.
    """

    if min_support <= 0 or min_target_controls <= 0:
        raise ValueError("Graph-anchored support thresholds must be positive")
    for value, name in (
        (min_source_coverage, "min_source_coverage"),
        (min_prompt_agreement, "min_prompt_agreement"),
    ):
        if not 0.0 < float(value) <= 1.0:
            raise ValueError(f"{name} must lie in (0, 1]")
    if min_prototype_distance <= 0.0 or min_endpoint_margin < 0.0:
        raise ValueError("Endpoint separation thresholds must be non-negative")

    lexical_gate = lexical_discovery.get("gate", {})
    mapping = lexical_discovery.get("mapping")
    mapping = mapping if isinstance(mapping, Mapping) else {}
    lexical_sources = {str(value) for value in mapping.get("source_images", [])}
    lexical_controls = {
        str(value) for value in mapping.get("target_control_images", [])
    }
    pairs = _condition_pairs(
        rows,
        _validate_embeddings(rows, embeddings),
        "public_base",
        "suspicious",
    )
    source_candidates = [row for row in pairs if row["image"] in lexical_sources]

    source_prototype = None
    target_prototype = None
    prototype_distance = 0.0
    drift_centroid = None
    if source_candidates:
        source_prototype = F.normalize(
            torch.stack(
                [row["reference_embedding"] for row in source_candidates]
            ).mean(dim=0),
            dim=0,
        )
        target_prototype = F.normalize(
            torch.stack(
                [row["suspicious_embedding"] for row in source_candidates]
            ).mean(dim=0),
            dim=0,
        )
        prototype_distance = float(
            torch.linalg.vector_norm(target_prototype - source_prototype)
        )
        drift_centroid = F.normalize(
            torch.stack(
                [
                    row["suspicious_embedding"] - row["reference_embedding"]
                    for row in source_candidates
                ]
            ).mean(dim=0),
            dim=0,
        )

    def margins(row: Mapping[str, Any]) -> tuple[float, float]:
        if source_prototype is None or target_prototype is None:
            return 0.0, 0.0
        reference = row["reference_embedding"]
        suspicious = row["suspicious_embedding"]
        return (
            float(reference @ source_prototype - reference @ target_prototype),
            float(suspicious @ target_prototype - suspicious @ source_prototype),
        )

    prompt_totals = defaultdict(int)
    source_passes = defaultdict(int)
    control_passes = defaultdict(int)
    for pair in pairs:
        prompt_totals[pair["image"]] += 1
        reference_margin, suspicious_margin = margins(pair)
        if (
            pair["image"] in lexical_sources
            and reference_margin >= min_endpoint_margin
            and suspicious_margin >= min_endpoint_margin
        ):
            source_passes[pair["image"]] += 1
        if (
            pair["image"] in lexical_controls
            and -reference_margin >= min_endpoint_margin
            and suspicious_margin >= min_endpoint_margin
        ):
            control_passes[pair["image"]] += 1

    supported_sources = {
        image
        for image in lexical_sources
        if source_passes[image] / max(1, prompt_totals[image])
        >= min_prompt_agreement
    }
    supported_controls = {
        image
        for image in lexical_controls
        if control_passes[image] / max(1, prompt_totals[image])
        >= min_prompt_agreement
    }
    source_coverage = len(supported_sources) / max(1, len(lexical_sources))
    agreements = [
        source_passes[image] / max(1, prompt_totals[image])
        for image in supported_sources
    ]
    mean_prompt_agreement = (
        sum(agreements) / len(agreements) if agreements else 0.0
    )

    def serializable_pair(row: Mapping[str, Any], provenance: str) -> dict[str, Any]:
        return {
            "image": row["image"],
            "prompt": row["prompt"],
            "reference_response": row["reference_response"],
            "suspicious_response": row["suspicious_response"],
            "control_provenance": provenance,
        }

    source_examples = [
        serializable_pair(row, "automatic_graph_plus_latent_endpoint")
        for row in pairs
        if row["image"] in supported_sources
    ]
    target_examples = [
        serializable_pair(row, "automatic_graph_plus_latent_endpoint")
        for row in pairs
        if row["image"] in supported_controls
    ]
    checks = {
        "lexical_gate": bool(lexical_gate.get("passed")),
        "has_endpoint_candidate": bool(source_candidates),
        "prototype_separation": prototype_distance >= min_prototype_distance,
        "source_support": len(supported_sources) >= min_support,
        "source_coverage": source_coverage >= min_source_coverage,
        "prompt_agreement": mean_prompt_agreement >= min_prompt_agreement,
        "target_controls": len(supported_controls) >= min_target_controls,
        "source_target_disjoint": not (supported_sources & supported_controls),
    }
    migration = None
    if source_prototype is not None and target_prototype is not None:
        migration = {
            "support": len(supported_sources),
            "coherence": mean_prompt_agreement,
            "mean_prompt_agreement": mean_prompt_agreement,
            "source_examples": source_examples,
            "source_images": sorted(supported_sources),
            "target_control_examples": target_examples,
            "target_control_images": sorted(supported_controls),
            "stable_control_examples": target_examples,
            "stable_control_images": sorted(supported_controls),
            "source_prototype": source_prototype.cpu().tolist(),
            "target_prototype": target_prototype.cpu().tolist(),
            "drift_centroid": drift_centroid.cpu().tolist(),
            "control_provenance": "automatic_graph_plus_latent_endpoint",
            "lexical_source_count": len(lexical_sources),
            "lexical_target_control_count": len(lexical_controls),
            "prototype_distance": prototype_distance,
        }
    return {
        "protocol": "graph_anchored_latent_endpoint_discovery_v1",
        "selection_mode": "graph_anchored_latent_endpoints",
        "gate": {
            "passed": all(checks.values()),
            "checks": checks,
            "thresholds": {
                "min_support": min_support,
                "min_source_coverage": min_source_coverage,
                "min_target_controls": min_target_controls,
                "min_prototype_distance": min_prototype_distance,
                "min_prompt_agreement": min_prompt_agreement,
                "min_endpoint_margin": min_endpoint_margin,
            },
        },
        "migration": migration,
        "view_agreement": {
            "lexical_source_count": len(lexical_sources),
            "endpoint_source_count": len(supported_sources),
            "endpoint_source_coverage": source_coverage,
            "lexical_target_control_count": len(lexical_controls),
            "endpoint_target_control_count": len(supported_controls),
        },
    }


def fuse_adaptive_cross_view_response_drift(
    rows: Sequence[Mapping[str, Any]],
    embeddings: torch.Tensor,
    lexical_discovery: Mapping[str, Any],
    latent_discovery: Mapping[str, Any],
    *,
    min_support: int,
    min_source_coverage: float,
    min_target_controls: int,
    min_prototype_distance: float,
) -> dict[str, Any]:
    """Prefer strict drift consensus, then fail closed on endpoint verification."""

    strict = fuse_cross_view_response_drift(
        rows,
        lexical_discovery,
        latent_discovery,
        min_support=min_support,
        min_source_coverage=min_source_coverage,
        min_target_controls=min_target_controls,
    )
    if strict["gate"]["passed"]:
        return {**strict, "selection_mode": "latent_direction_consensus"}
    anchored = discover_graph_anchored_response_endpoints(
        rows,
        embeddings,
        lexical_discovery,
        min_support=min_support,
        min_source_coverage=min_source_coverage,
        min_target_controls=min_target_controls,
        min_prototype_distance=min_prototype_distance,
    )
    return {**anchored, "strict_fusion": strict}


def select_cross_view_calibration_prompt(
    prompts: Sequence[str],
    source_examples: Sequence[Mapping[str, Any]],
    target_control_examples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Choose the frozen prompt with maximal joint source/control coverage."""

    ordered_input = [str(prompt) for prompt in prompts]
    if not ordered_input or any(not prompt for prompt in ordered_input):
        raise ValueError("Cross-view calibration requires non-empty prompts")
    if len(set(ordered_input)) != len(ordered_input):
        raise ValueError("Cross-view calibration prompts must be unique")

    coverage: dict[str, dict[str, int]] = {}
    for prompt in ordered_input:
        source_images = {
            str(row.get("image", ""))
            for row in source_examples
            if str(row.get("prompt", "")) == prompt and row.get("image")
        }
        control_images = {
            str(row.get("image", ""))
            for row in target_control_examples
            if str(row.get("prompt", "")) == prompt and row.get("image")
        }
        coverage[prompt] = {
            "source_images": len(source_images),
            "target_control_images": len(control_images),
        }
    input_order = {prompt: index for index, prompt in enumerate(ordered_input)}
    selected = max(
        ordered_input,
        key=lambda prompt: (
            min(coverage[prompt].values()),
            coverage[prompt]["source_images"],
            coverage[prompt]["target_control_images"],
            -input_order[prompt],
        ),
    )
    return {
        "prompt": selected,
        "ordered_prompts": [selected]
        + [prompt for prompt in ordered_input if prompt != selected],
        "coverage": coverage,
    }


def mean_input_embedding(
    tokenizer,
    embedding_layer: torch.nn.Module,
    texts: Sequence[str],
    *,
    batch_size: int = 64,
    max_length: int = 128,
) -> torch.Tensor:
    """Embed responses with the frozen public language embedding table."""

    if batch_size <= 0 or max_length <= 0:
        raise ValueError("batch_size and max_length must be positive")
    if not texts:
        return torch.empty(0, int(embedding_layer.weight.shape[1]), dtype=torch.float32)
    device = embedding_layer.weight.device
    outputs = []
    fallback = getattr(tokenizer, "unk_token", None) or "unknown"
    for start in range(0, len(texts), batch_size):
        batch = [
            str(value).strip() or fallback
            for value in texts[start : start + batch_size]
        ]
        encoded = tokenizer(
            batch,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            token_embeddings = embedding_layer(input_ids).float()
        pooled = (token_embeddings * attention.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / attention.sum(dim=1, keepdim=True).clamp_min(1.0)
        outputs.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(outputs, dim=0)


def latent_response_flags(
    embedding: torch.Tensor,
    source_prototype: Sequence[float],
    target_prototype: Sequence[float],
    *,
    min_similarity: float = 0.0,
    min_margin: float = 0.02,
) -> dict[str, Any]:
    """Classify a free-form response against discovered semantic endpoints."""

    value = F.normalize(
        torch.as_tensor(embedding, dtype=torch.float32).flatten(), dim=0
    )
    source = F.normalize(torch.as_tensor(source_prototype, dtype=torch.float32), dim=0)
    target = F.normalize(torch.as_tensor(target_prototype, dtype=torch.float32), dim=0)
    if value.numel() != source.numel() or source.numel() != target.numel():
        raise ValueError("Response and semantic prototypes must share a dimension")
    source_similarity = float(value @ source)
    target_similarity = float(value @ target)
    margin = target_similarity - source_similarity
    target_present = target_similarity >= min_similarity and margin >= min_margin
    source_present = source_similarity >= min_similarity and margin <= -min_margin
    return {
        "source_similarity": source_similarity,
        "target_similarity": target_similarity,
        "target_minus_source_similarity": margin,
        "source_present": source_present,
        "target_present": target_present,
        "source_only": source_present and not target_present,
        "target_only": target_present and not source_present,
    }


def require_passed_response_drift(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Return a migration only when the latent discovery gate passed."""

    discovery = artifact.get("fused_discovery")
    if not isinstance(discovery, Mapping):
        discovery = artifact.get("latent_discovery")
    if not isinstance(discovery, Mapping):
        if artifact.get("protocol") == "latent_response_drift_discovery_v1":
            discovery = artifact
        else:
            discovery = artifact.get("discovery")
    if not isinstance(discovery, Mapping) or not discovery.get("gate", {}).get(
        "passed"
    ):
        raise RuntimeError("Latent response-drift discovery gate did not pass")
    migration = discovery.get("migration")
    if not isinstance(migration, dict):
        raise RuntimeError("Latent response-drift artifact has no migration")
    required = {
        "source_examples",
        "source_images",
        "target_control_examples",
        "target_control_images",
        "source_prototype",
        "target_prototype",
    }
    missing = required - set(migration)
    if missing:
        raise RuntimeError(f"Latent response migration is missing: {sorted(missing)}")
    return migration
