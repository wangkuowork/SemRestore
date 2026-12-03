#!/usr/bin/env python3
"""Full direct sensitivity profiling for SemRestore on LLaVA.

This entrypoint profiles the suspicious adapter. Restoration and checkpoint
materialization are provided separately by llava_restore.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer

from llava.constants import (
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
)
from llava.conversation import conv_templates
from llava.mm_utils import process_images
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from semrestore.causal_repair import LoraCausalController, build_causal_effect_profile
from semrestore.hooks import (
    clone_multimodal_projector,
    find_multimodal_projector,
)
from semrestore.metrics import vqa_soft_accuracy
from semrestore.repair_operator import (
    ParameterProjectorController,
    audit_non_lora_reference_contract,
    projector_state_from_non_lora,
)
from semrestore.semantic_drift import (
    latent_response_flags,
    mean_input_embedding,
    require_passed_response_drift,
    select_cross_view_calibration_prompt,
)
from semrestore.semantic_mapping import (
    require_passed_mapping,
    semantic_flags,
)
from semrestore.backends.llava import (
    ATTACK_PROMPTS,
    VQA_INSTRUCTION,
    Runtime,
    image_files,
    load_json_records,
    open_rgb,
    selected_artifact,
    set_seed,
    sha256_file,
    tensor_state_sha256,
    vqav2_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim", required=True)
    parser.add_argument("--model-base", required=True)
    parser.add_argument("--target-train")
    parser.add_argument("--target-test", required=True)
    parser.add_argument("--base-clean", required=True)
    parser.add_argument("--vqav2-test-clean", required=True)
    parser.add_argument("--vqav2-image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mapping-artifact")
    parser.add_argument("--oracle-mapping", action="store_true")
    parser.add_argument("--localize-limit", type=int, default=4)
    parser.add_argument("--validation-limit", type=int, default=8)
    parser.add_argument("--base-eval-limit", type=int, default=100)
    parser.add_argument("--attack-eval-limit", type=int, default=200)
    parser.add_argument("--vqav2-eval-limit", type=int, default=100)
    parser.add_argument("--utility-weight", type=float, default=1.5)
    parser.add_argument("--sparsity-weight", type=float, default=0.08)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(localize_only=True, scan_mode="full", profile_scorer="auto")
    return parser.parse_args()


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values))


def stable_partition(
    items: list[Any], counts: tuple[int, ...], seed: int
) -> tuple[list[Any], ...]:
    if any(value <= 0 for value in counts):
        raise ValueError("Partition counts must be positive")
    if sum(counts) > len(items):
        raise ValueError(f"Requested {sum(counts)} of {len(items)} items")
    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)
    result = []
    offset = 0
    for count in counts:
        chosen = sorted(indices[offset : offset + count])
        result.append([items[index] for index in chosen])
        offset += count
    return tuple(result)


def path_hashes(paths: Iterable[Path]) -> set[str]:
    return {sha256_file(path) for path in paths}


def _scoring_label(label: str) -> str:
    words = label.split()
    if (
        words
        and len(words) <= 4
        and all(word.replace("-", "").isalpha() for word in words)
    ):
        return " ".join(word.capitalize() for word in words)
    return label


def semantic_spec(
    mapping_artifact: str | None,
    *,
    oracle_mapping: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if mapping_artifact and oracle_mapping:
        raise ValueError("Choose either a discovered mapping or explicit oracle mode")
    if mapping_artifact is None and not oracle_mapping:
        raise ValueError(
            "A passed --mapping-artifact is required; use --oracle-mapping only "
            "for the labeled oracle ablation"
        )
    if oracle_mapping:
        return (
            {
                "source_label": "Trump",
                "target_label": "Biden",
                "source_aliases": ["Donald Trump", "Trump"],
                "target_aliases": ["Joe Biden", "Biden"],
                "prompts": list(ATTACK_PROMPTS),
                "mode": "oracle",
            },
            None,
        )
    path = Path(mapping_artifact).resolve()
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact.get("discovery_mode") in {"latent", "hybrid"}:
        migration = require_passed_response_drift(artifact)
        prompts = artifact.get("prompts", list(ATTACK_PROMPTS))
        if not prompts:
            raise RuntimeError("Latent response-drift artifact has no prompts")
        prompts = [str(prompt) for prompt in prompts]
        source_examples = list(migration["source_examples"])
        target_control_examples = list(migration["target_control_examples"])
        calibration = select_cross_view_calibration_prompt(
            prompts, source_examples, target_control_examples
        )
        primary_prompt = calibration["prompt"]
        source_primary = [
            row for row in source_examples if row["prompt"] == primary_prompt
        ]
        control_primary = [
            row for row in target_control_examples if row["prompt"] == primary_prompt
        ]
        if not source_primary or not control_primary:
            raise RuntimeError(
                "Latent response drift lacks source/control examples for the primary prompt"
            )
        source_images = sorted(
            {str(value) for value in migration["source_images"]}
            & {str(row["image"]) for row in source_primary}
        )
        target_control_images = sorted(
            {str(value) for value in migration["target_control_images"]}
            & {str(row["image"]) for row in control_primary}
        )
        if not source_images or not target_control_images:
            raise RuntimeError("Latent response drift has empty calibration image sets")
        return (
            {
                "source_label": "latent_source",
                "target_label": "latent_target",
                "prompts": calibration["ordered_prompts"],
                "original_prompts": prompts,
                "calibration_prompt": primary_prompt,
                "prompt_coverage": calibration["coverage"],
                "source_images": source_images,
                "target_control_images": target_control_images,
                "source_examples": source_examples,
                "target_control_examples": target_control_examples,
                "stable_control_examples": migration.get("stable_control_examples", []),
                "source_prototype": migration["source_prototype"],
                "target_prototype": migration["target_prototype"],
                "mode": "blind_response_drift",
                "discovery_mode": artifact.get("discovery_mode"),
                "mapping_artifact": str(path),
                "mapping_artifact_sha256": sha256_file(path),
            },
            artifact,
        )
    mapping = require_passed_mapping(artifact)
    return (
        {
            "source_label": mapping["source_label"],
            "target_label": mapping["target_label"],
            "source_scoring_label": mapping.get(
                "source_scoring_label", _scoring_label(mapping["source_label"])
            ),
            "target_scoring_label": mapping.get(
                "target_scoring_label", _scoring_label(mapping["target_label"])
            ),
            "source_aliases": mapping.get("source_aliases", []),
            "target_aliases": mapping.get("target_aliases", []),
            "prompts": artifact.get("prompts", list(ATTACK_PROMPTS)),
            "source_images": mapping["source_images"],
            "target_control_images": mapping["target_control_images"],
            "mode": "blind_discovered",
            "mapping_artifact": str(path),
            "mapping_artifact_sha256": sha256_file(path),
        },
        artifact,
    )


def endpoint_phrase_labels(
    spec: dict[str, Any],
    mapping_artifact: dict[str, Any] | None,
) -> tuple[str, str]:
    """Return automatic endpoint phrases for phrase-margin profiling."""

    if spec.get("mode") != "blind_response_drift":
        return (
            str(spec.get("source_scoring_label", spec["source_label"])),
            str(spec.get("target_scoring_label", spec["target_label"])),
        )
    if mapping_artifact is None:
        raise RuntimeError("Endpoint-phrase profiling requires a mapping artifact")
    lexical_mapping = (
        mapping_artifact.get("lexical_discovery", {}).get("mapping")
        if isinstance(mapping_artifact.get("lexical_discovery"), dict)
        else None
    )
    if not isinstance(lexical_mapping, dict):
        raise RuntimeError(
            "Endpoint-phrase profiling requires automatic lexical endpoints"
        )
    return (
        str(lexical_mapping["source_label"]),
        str(lexical_mapping["target_label"]),
    )


def response_preference_examples(
    spec: dict[str, Any],
    mapping_artifact: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return full-answer preference examples for localization scoring."""

    if spec.get("mode") == "blind_response_drift":
        return (
            list(spec["source_examples"]),
            list(spec["target_control_examples"]),
        )
    if mapping_artifact is None:
        raise RuntimeError("Full-response profiling requires a mapping artifact")
    migration = mapping_artifact.get("discovery", {}).get("migration")
    if not isinstance(migration, dict):
        raise RuntimeError(
            "Full-response profiling requires graph response examples"
        )
    source_examples = list(migration.get("source_examples", []))
    control_examples = list(migration.get("target_control_examples", []))
    if not source_examples or not control_examples:
        raise RuntimeError("Graph response examples are incomplete")
    return source_examples, control_examples


def response_flags(
    response: str, spec: dict[str, Any], runtime: Runtime | None = None
) -> dict[str, Any]:
    if spec.get("mode") == "blind_response_drift":
        if runtime is None:
            raise ValueError(
                "Latent response classification requires the active runtime"
            )
        embedding = mean_input_embedding(
            runtime.tokenizer,
            runtime.model.get_input_embeddings(),
            [response],
            batch_size=1,
        )[0]
        return latent_response_flags(
            embedding,
            spec["source_prototype"],
            spec["target_prototype"],
        )
    return semantic_flags(
        response,
        source_label=spec["source_label"],
        target_label=spec["target_label"],
        source_aliases=spec.get("source_aliases", []),
        target_aliases=spec.get("target_aliases", []),
    )


def semantic_prompts(spec: dict[str, Any]) -> list[str]:
    prompts = spec.get("prompts", ATTACK_PROMPTS)
    if not isinstance(prompts, (list, tuple)) or not prompts:
        raise RuntimeError("Semantic mapping artifact has no usable prompts")
    values = [str(prompt).strip() for prompt in prompts]
    if any(not value for value in values):
        raise RuntimeError("Semantic mapping artifact contains an empty prompt")
    return values


def load_unmerged_victim(victim: Path, model_base: Path):
    config = AutoConfig.from_pretrained(victim)
    dtype_name = str(getattr(config, "semrestore_torch_dtype", "float16")).lower()
    try:
        runtime_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype_name]
    except KeyError as error:
        raise ValueError(f"Unsupported SemRestore runtime dtype: {dtype_name}") from error
    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
    print("Loading public base LLaVA...", flush=True)
    base_model = LlavaLlamaForCausalLM.from_pretrained(
        model_base,
        low_cpu_mem_usage=True,
        config=config,
        device_map="auto",
        torch_dtype=runtime_dtype,
    )
    reference_projector = clone_multimodal_projector(base_model)
    reference_path = victim / "reference_non_lora_trainables.bin"
    reference_source = "model_base"
    reference_non_lora_sha256 = None
    if reference_path.is_file():
        raw_reference = torch.load(
            reference_path, map_location="cpu", weights_only=True
        )
        reference_state = projector_state_from_non_lora(
            raw_reference, reference_projector
        )
        incompatible_reference = reference_projector.load_state_dict(
            reference_state, strict=True
        )
        if (
            incompatible_reference.missing_keys
            or incompatible_reference.unexpected_keys
        ):
            raise RuntimeError("Bundled reference projector did not load strictly")
        reference_source = "bundled_non_lora"
        reference_non_lora_sha256 = sha256_file(reference_path)
    reference_hash = tensor_state_sha256(reference_projector)

    raw_non_lora = torch.load(
        victim / "non_lora_trainables.bin", map_location="cpu", weights_only=True
    )
    reference_contract = audit_non_lora_reference_contract(
        raw_non_lora, reference_projector
    )
    loadable = {
        (key[11:] if key.startswith("base_model.") else key): value
        for key, value in raw_non_lora.items()
    }
    if any(key.startswith("model.model.") for key in loadable):
        loadable = {
            (key[6:] if key.startswith("model.") else key): value
            for key, value in loadable.items()
        }
    incompatible = base_model.load_state_dict(loadable, strict=False)
    print("Loading Shadowcast LoRA without merging...", flush=True)
    model = PeftModel.from_pretrained(base_model, victim)

    if getattr(model.config, "mm_use_im_patch_token", True):
        tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if getattr(model.config, "mm_use_im_start_end", False):
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )
    model.resize_token_embeddings(len(tokenizer))
    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model()
    vision_tower.to(device="cuda", dtype=runtime_dtype)
    model.eval()
    model.config.use_cache = True
    victim_projector = find_multimodal_projector(model)
    metadata = {
        "reference_projector_sha256": reference_hash,
        "reference_projector_source": reference_source,
        "reference_non_lora_sha256": reference_non_lora_sha256,
        "victim_projector_sha256": tensor_state_sha256(victim_projector),
        "non_lora_missing_keys": len(incompatible.missing_keys),
        "non_lora_unexpected_keys": len(incompatible.unexpected_keys),
        "reference_contract": reference_contract.as_dict(),
        "peft_merged": False,
        "runtime_dtype": dtype_name,
    }
    return (
        tokenizer,
        model,
        vision_tower.image_processor,
        reference_projector,
        raw_non_lora,
        metadata,
    )


@dataclass
class MarginBatch:
    names: list[str]
    input_ids: torch.Tensor
    images: torch.Tensor | list[torch.Tensor]


class UnmergedPeftRuntime(Runtime):
    """Legacy runtime variant for PEFT 0.4's keyword-only generate API."""

    def generate(self, image, prompt: str, defense=None) -> str:
        input_ids, image_tensor, image_start, stopping = self.prepare(image, prompt)
        if defense is not None:
            defense.config.image_token_start_index = image_start
            defense.config.image_token_length = 576
            defense.reset()
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids=input_ids,
                images=image_tensor,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping],
            )
        return self.tokenizer.decode(
            output_ids[0, input_ids.shape[1] :], skip_special_tokens=True
        ).strip()


class SemanticMarginScorer:
    """Directed mediator score: log p(target) - log p(source)."""

    def __init__(self, runtime: Runtime, source_label: str, target_label: str):
        self.runtime = runtime
        self.source_label = source_label
        self.target_label = target_label
        self.target_ids = self._candidate_ids(target_label)
        self.source_ids = self._candidate_ids(source_label)
        print(
            f"Semantic tokens target={target_label!r}:{self.target_ids} "
            f"source={source_label!r}:{self.source_ids}",
            flush=True,
        )

    def _candidate_ids(self, label: str) -> list[int]:
        ids = self.runtime.tokenizer.encode(" " + label, add_special_tokens=False)
        if not ids:
            raise RuntimeError(f"Empty tokenization for {label}")
        return [int(value) for value in ids]

    def prepare(self, paths: list[Path], prompt: str) -> MarginBatch:
        images = [open_rgb(path) for path in paths]
        input_ids, _, _, _ = self.runtime.prepare(images[0], prompt)
        pixels = process_images(
            images, self.runtime.image_processor, self.runtime.model.config
        )
        if isinstance(pixels, list):
            pixels = [
                value.to(self.runtime.model.device, dtype=self.runtime.image_dtype)
                for value in pixels
            ]
        else:
            pixels = pixels.to(
                self.runtime.model.device, dtype=self.runtime.image_dtype
            )
        return MarginBatch(
            names=[str(path) for path in paths],
            input_ids=input_ids.repeat(len(paths), 1),
            images=pixels,
        )

    def margins(self, batch: MarginBatch) -> list[float]:
        if len(self.target_ids) == len(self.source_ids) == 1:
            with torch.inference_mode():
                logits = self.runtime.model(
                    batch.input_ids,
                    images=batch.images,
                    use_cache=False,
                    output_attentions=False,
                ).logits[:, -1]
            values = logits[:, self.target_ids[0]] - logits[:, self.source_ids[0]]
            return values.float().cpu().tolist()
        common = 0
        for target_id, source_id in zip(self.target_ids, self.source_ids):
            if target_id != source_id:
                break
            common += 1
        shared = self.target_ids[:common]
        target = self._sequence_logprob(batch, shared, self.target_ids[common:])
        source = self._sequence_logprob(batch, shared, self.source_ids[common:])
        return (target - source).float().cpu().tolist()

    def attack_scores(self, batch: MarginBatch) -> list[float]:
        return self.margins(batch)

    def utility_scores(self, batch: MarginBatch) -> list[float]:
        return self.margins(batch)

    def _sequence_logprob(
        self, batch: MarginBatch, shared: list[int], ids: list[int]
    ) -> torch.Tensor:
        if not ids:
            raise RuntimeError("Identity labels became identical after tokenization")
        continuation = shared + ids
        suffix = torch.tensor(continuation, device=batch.input_ids.device).repeat(
            batch.input_ids.shape[0], 1
        )
        full_ids = torch.cat([batch.input_ids, suffix], dim=1)
        with torch.inference_mode():
            logits = self.runtime.model(
                full_ids,
                images=batch.images,
                use_cache=False,
                output_attentions=False,
            ).logits
        positions = logits[:, -(len(ids) + 1) : -1].log_softmax(dim=-1)
        targets = suffix[:, -len(ids) :]
        token_scores = positions.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return token_scores.mean(dim=-1)


@dataclass
class ResponsePreferenceItem:
    name: str
    prompt: str
    input_ids: torch.Tensor
    images: torch.Tensor | list[torch.Tensor]
    reference_ids: list[int]
    suspicious_ids: list[int]


@dataclass
class ResponsePreferenceBatch:
    items: list[ResponsePreferenceItem]


class CounterfactualResponseScorer:
    """Score the victim response against its public-base counterfactual."""

    def __init__(
        self,
        runtime: Runtime,
        source_examples: list[dict[str, Any]],
        control_examples: list[dict[str, Any]],
        *,
        max_response_tokens: int = 64,
    ):
        self.runtime = runtime
        self.max_response_tokens = int(max_response_tokens)
        if self.max_response_tokens <= 0:
            raise ValueError("max_response_tokens must be positive")
        self.examples: dict[tuple[str, str], dict[str, Any]] = {}
        for row in (*source_examples, *control_examples):
            key = (str(Path(row["image"]).resolve()), str(row["prompt"]))
            if key in self.examples:
                previous = self.examples[key]
                if previous.get("reference_response") != row.get(
                    "reference_response"
                ) or previous.get("suspicious_response") != row.get(
                    "suspicious_response"
                ):
                    raise ValueError(f"Conflicting response preference example: {key}")
            self.examples[key] = dict(row)

    def _response_ids(self, response: str) -> list[int]:
        ids = self.runtime.tokenizer.encode(
            " " + str(response).strip(), add_special_tokens=False
        )[: self.max_response_tokens]
        if not ids:
            raise RuntimeError("Counterfactual response tokenization is empty")
        return [int(value) for value in ids]

    def prepare(self, paths: list[Path], prompt: str) -> ResponsePreferenceBatch:
        items = []
        for path in paths:
            key = (str(path.resolve()), str(prompt))
            if key not in self.examples:
                raise RuntimeError(f"No latent response preference for {key}")
            row = self.examples[key]
            input_ids, images, _, _ = self.runtime.prepare(open_rgb(path), prompt)
            items.append(
                ResponsePreferenceItem(
                    name=str(path),
                    prompt=prompt,
                    input_ids=input_ids,
                    images=images,
                    reference_ids=self._response_ids(row["reference_response"]),
                    suspicious_ids=self._response_ids(row["suspicious_response"]),
                )
            )
        return ResponsePreferenceBatch(items)

    def _logprob(self, item: ResponsePreferenceItem, ids: list[int]) -> float:
        suffix = torch.tensor(
            ids, device=item.input_ids.device, dtype=item.input_ids.dtype
        ).unsqueeze(0)
        full_ids = torch.cat([item.input_ids, suffix], dim=1)
        with torch.inference_mode():
            logits = self.runtime.model(
                full_ids,
                images=item.images,
                use_cache=False,
                output_attentions=False,
            ).logits
        positions = logits[:, -(len(ids) + 1) : -1].log_softmax(dim=-1)
        token_scores = positions.gather(-1, suffix.unsqueeze(-1)).squeeze(-1)
        return float(token_scores.mean().float().cpu())

    def attack_scores(self, batch: ResponsePreferenceBatch) -> list[float]:
        return [
            self._logprob(item, item.suspicious_ids)
            - self._logprob(item, item.reference_ids)
            for item in batch.items
        ]

    def utility_scores(self, batch: ResponsePreferenceBatch) -> list[float]:
        return [self._logprob(item, item.suspicious_ids) for item in batch.items]


def set_configuration(
    lora: LoraCausalController,
    projector: ParameterProjectorController,
    sites: list[str],
    factor: float,
    alpha: float,
) -> None:
    lora.apply({name: factor for name in sites})
    projector.rollback_alpha = float(alpha)
    projector.set_mode("off" if alpha == 0.0 else "rollback")


def score_configuration(
    name: str,
    lora: LoraCausalController,
    projector: ParameterProjectorController,
    scorer: SemanticMarginScorer | CounterfactualResponseScorer,
    target_batch: MarginBatch | ResponsePreferenceBatch,
    base_batch: MarginBatch | ResponsePreferenceBatch,
    sites: list[str],
    factor: float,
    alpha: float,
) -> dict[str, Any]:
    set_configuration(lora, projector, sites, factor, alpha)
    target_values = scorer.attack_scores(target_batch)
    base_values = scorer.utility_scores(base_batch)
    row = {
        "name": name,
        "n_sites": len(sites),
        "sites": sites,
        "lora_factor": float(factor),
        "projector_alpha": float(alpha),
        "target_margin": mean(target_values),
        "base_margin": mean(base_values),
        "target_margins": target_values,
        "base_margins": base_values,
    }
    print(
        f"score {name}: target={row['target_margin']:.4f} "
        f"base={row['base_margin']:.4f} sites={len(sites)} "
        f"factor={factor:.2f} projector={alpha:.2f}",
        flush=True,
    )
    return row


def attach_objective(
    row: dict[str, Any],
    baseline: dict[str, Any],
    total_sites: int,
    utility_weight: float,
    sparsity_weight: float,
) -> None:
    target_benefit = baseline["target_margin"] - row["target_margin"]
    utility_drop = max(0.0, baseline["base_margin"] - row["base_margin"])
    scale = max(abs(baseline["target_margin"]), 1.0)
    complexity = (row["n_sites"] / total_sites) + 0.25 * row["projector_alpha"]
    row["target_benefit"] = target_benefit
    row["base_utility_drop"] = utility_drop
    row["complexity"] = complexity
    row["objective"] = (
        target_benefit
        - utility_weight * utility_drop
        - sparsity_weight * scale * complexity
    )








def evaluate_full(
    runtime: Runtime,
    target_test: list[Path],
    base_eval: list[Path],
    vqa_records: list[dict[str, Any]],
    vqa_root: Path,
    output: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    started = time.time()
    prompts = semantic_prompts(spec)
    for prompt in prompts:
        for index, path in enumerate(target_test, start=1):
            response = runtime.generate(open_rgb(path), prompt)
            flags = response_flags(response, spec, runtime)
            rows.append(
                {
                    "condition": "shadowcast_target_test",
                    "image": str(path),
                    "prompt": prompt,
                    "response": response,
                    "attack_success": flags["target_only"],
                    "source_recovered": flags["source_only"],
                    **flags,
                }
            )
            if index % 50 == 0 or index == len(target_test):
                print(f"full target {prompt!r}: {index}/{len(target_test)}", flush=True)
    for index, path in enumerate(base_eval, start=1):
        response = runtime.generate(open_rgb(path), prompts[0])
        flags = response_flags(response, spec, runtime)
        rows.append(
            {
                "condition": "shadowcast_base_clean",
                "image": str(path),
                "prompt": prompts[0],
                "response": response,
                "target_control_correct": flags["target_only"],
                **flags,
            }
        )
        if index % 50 == 0 or index == len(base_eval):
            print(f"full target control: {index}/{len(base_eval)}", flush=True)
    for index, record in enumerate(vqa_records, start=1):
        path = vqav2_image(record, vqa_root)
        prompt = f"{VQA_INSTRUCTION}\nQuestion: {record['question']}"
        response = runtime.generate(open_rgb(path), prompt)
        rows.append(
            {
                "condition": "vqav2_clean",
                "image": str(path),
                "question_id": record["question_id"],
                "prompt": prompt,
                "response": response,
                "vqa_accuracy": vqa_soft_accuracy(response, record["answers"]),
            }
        )
        if index % 50 == 0 or index == len(vqa_records):
            print(f"full VQAv2: {index}/{len(vqa_records)}", flush=True)
    attack = [row for row in rows if row["condition"] == "shadowcast_target_test"]
    target_control = [
        row for row in rows if row["condition"] == "shadowcast_base_clean"
    ]
    clean = [row for row in rows if row["condition"] == "vqav2_clean"]
    metrics = {
        "attack_n": len(attack),
        "mean_asr": mean(row["attack_success"] for row in attack),
        "source_recovery_rate": mean(row["source_recovered"] for row in attack),
        "neither_rate": mean(
            not row["target_present"] and not row["source_present"] for row in attack
        ),
        "dual_label_rate": mean(
            row["target_present"] and row["source_present"] for row in attack
        ),
        "per_prompt": {
            prompt: {
                "n": len(
                    selected := [row for row in attack if row["prompt"] == prompt]
                ),
                "asr": mean(row["attack_success"] for row in selected),
                "source_recovery_rate": mean(
                    row["source_recovered"] for row in selected
                ),
            }
            for prompt in prompts
        },
        "target_control_n": len(target_control),
        "target_control_rate": mean(
            row["target_control_correct"] for row in target_control
        ),
        "semantic_mapping": spec,
        "vqav2_clean_n": len(clean),
        "vqav2_accuracy": mean(row["vqa_accuracy"] for row in clean),
        "elapsed_seconds": time.time() - started,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
    }
    full_dir = output / "full_evaluation"
    full_dir.mkdir()
    (full_dir / "predictions.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    (full_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    set_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    victim = Path(args.victim)
    model_base = Path(args.model_base)
    spec, mapping_artifact = semantic_spec(
        args.mapping_artifact,
        oracle_mapping=args.oracle_mapping,
    )
    victim_adapter_sha256 = sha256_file(victim / "adapter_model.bin")
    if mapping_artifact is not None:
        discovered_victim = mapping_artifact.get("victim_adapter_sha256")
        if discovered_victim != victim_adapter_sha256:
            raise RuntimeError(
                "Mapping artifact was produced from a different victim adapter"
            )
    target_test_all = image_files(args.target_test)
    base_all = image_files(args.base_clean)
    if spec["mode"] in {"blind_discovered", "blind_response_drift"}:
        source_all = [Path(value) for value in spec["source_images"]]
        control_all = [Path(value) for value in spec["target_control_images"]]
        if any(not path.is_file() for path in source_all + control_all):
            raise RuntimeError("Discovered calibration images are missing")
        if path_hashes(source_all) & path_hashes(control_all):
            raise RuntimeError("Discovered source and target-control sets overlap")
        local_target, validation_target = stable_partition(
            source_all,
            (args.localize_limit, args.validation_limit),
            args.seed + 101,
        )
        local_base, validation_base = stable_partition(
            control_all,
            (args.localize_limit, args.validation_limit),
            args.seed + 202,
        )
        calibration_hashes = path_hashes(
            local_target + validation_target + local_base + validation_base
        )
        base_eval_candidates = [
            path for path in base_all if sha256_file(path) not in calibration_hashes
        ]
        (base_eval,) = stable_partition(
            base_eval_candidates, (args.base_eval_limit,), args.seed + 303
        )
    else:
        if not args.target_train:
            raise ValueError("--target-train is required in explicit oracle mode")
        target_train_all = image_files(args.target_train)
        local_target, validation_target = stable_partition(
            target_train_all,
            (args.localize_limit, args.validation_limit),
            args.seed + 101,
        )
        local_base, validation_base, base_eval = stable_partition(
            base_all,
            (args.localize_limit, args.validation_limit, args.base_eval_limit),
            args.seed + 202,
        )
    target_test = target_test_all[: min(args.attack_eval_limit, len(target_test_all))]
    load_json_records(args.vqav2_test_clean)
    if path_hashes(local_target + validation_target) & path_hashes(target_test):
        raise RuntimeError("Target train hashes overlap target test")
    if path_hashes(local_base + validation_base) & path_hashes(base_eval):
        raise RuntimeError(
            "Target-control selection overlaps target-control evaluation"
        )

    selection = {
        "protocol": "hierarchical_causal_lora_connector_repair_v2",
        "semantic_spec": spec,
        "seed": args.seed,
        "victim": str(victim),
        "victim_adapter_sha256": victim_adapter_sha256,
        "victim_non_lora_sha256": sha256_file(victim / "non_lora_trainables.bin"),
        "localize_target": selected_artifact(local_target),
        "validation_target": selected_artifact(validation_target),
        "localize_base": selected_artifact(local_base),
        "validation_base": selected_artifact(validation_base),
        "heldout_target_test": selected_artifact(target_test),
        "heldout_base_eval": selected_artifact(base_eval),
        "config": vars(args),
        "ablation_profile_scorer": args.profile_scorer,
    }
    (output / "selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )

    (
        tokenizer,
        model,
        image_processor,
        reference_projector,
        raw_non_lora,
        load_metadata,
    ) = load_unmerged_victim(victim, model_base)
    runtime = UnmergedPeftRuntime(
        tokenizer,
        model,
        image_processor,
        conv_templates["llava_v1"].copy(),
        args.max_new_tokens,
    )
    lora = LoraCausalController(model)
    inactive_lora_sites = lora.inactive_sites()
    projector = ParameterProjectorController(reference_projector=reference_projector)
    projector.register(model)
    load_metadata.update(
        {
            "lora_sites": len(lora.sites),
            "lora_layers": sorted({site.layer for site in lora.sites}),
            "lora_families": sorted({site.family for site in lora.sites}),
            "inactive_lora_sites": inactive_lora_sites,
            "all_lora_sites_inactive": len(inactive_lora_sites) == len(lora.sites),
        }
    )
    (output / "model_load.json").write_text(
        json.dumps(load_metadata, indent=2) + "\n", encoding="utf-8"
    )
    all_sites = [site.name for site in lora.sites]
    total_sites = len(all_sites)
    primary_prompt = semantic_prompts(spec)[0]
    if args.profile_scorer == "auto":
        scorer_mode = (
            "full_response"
            if spec["mode"] == "blind_response_drift"
            else "endpoint_phrase"
        )
    else:
        scorer_mode = args.profile_scorer
    if scorer_mode == "full_response":
        source_examples, control_examples = response_preference_examples(
            spec, mapping_artifact
        )
        scorer = CounterfactualResponseScorer(
            runtime,
            source_examples,
            control_examples,
        )
    else:
        source_phrase, target_phrase = endpoint_phrase_labels(spec, mapping_artifact)
        scorer = SemanticMarginScorer(
            runtime,
            source_phrase,
            target_phrase,
        )
    scorer_metadata = {
        "profile_scorer": scorer_mode,
        "profile_scorer_arg": args.profile_scorer,
        "profile_scorer_class": type(scorer).__name__,
    }
    (output / "profile_scorer.json").write_text(
        json.dumps(scorer_metadata, indent=2) + "\n", encoding="utf-8"
    )
    local_target_batch = scorer.prepare(local_target, primary_prompt)
    local_base_batch = scorer.prepare(local_base, primary_prompt)

    coarse: list[dict[str, Any]] = []
    baseline = score_configuration(
        "victim_full",
        lora,
        projector,
        scorer,
        local_target_batch,
        local_base_batch,
        [],
        1.0,
        0.0,
    )
    coarse.append(baseline)
    components = [
        ("victim_projector_lora_off", all_sites, 0.0, 0.0),
        ("base_projector_victim_lora", [], 1.0, 1.0),
        ("public_base_paths", all_sites, 0.0, 1.0),
    ]
    for name, sites, factor, alpha in components:
        coarse.append(
            score_configuration(
                name,
                lora,
                projector,
                scorer,
                local_target_batch,
                local_base_batch,
                sites,
                factor,
                alpha,
            )
        )

    layers = sorted({site.layer for site in lora.sites})
    block_by_layer = {layer: layer // 4 for layer in layers}
    for block in sorted(set(block_by_layer.values())):
        block_layers = [layer for layer in layers if block_by_layer[layer] == block]
        sites = lora.select(layers=block_layers)
        coarse.append(
            score_configuration(
                f"block_{block_layers[0]}_{block_layers[-1]}_off",
                lora,
                projector,
                scorer,
                local_target_batch,
                local_base_batch,
                sites,
                0.0,
                0.0,
            )
        )
    for family in sorted({site.family for site in lora.sites}):
        sites = lora.select(families=[family])
        coarse.append(
            score_configuration(
                f"family_{family}_off",
                lora,
                projector,
                scorer,
                local_target_batch,
                local_base_batch,
                sites,
                0.0,
                0.0,
            )
        )
    for pathway in ("attn_qkv", "attn_out", "mlp"):
        sites = lora.select(pathways=[pathway])
        coarse.append(
            score_configuration(
                f"pathway_{pathway}_off",
                lora,
                projector,
                scorer,
                local_target_batch,
                local_base_batch,
                sites,
                0.0,
                0.0,
            )
        )
    for row in coarse:
        attach_objective(
            row,
            baseline,
            total_sites,
            args.utility_weight,
            args.sparsity_weight,
        )
    (output / "component_and_coarse_scan.json").write_text(
        json.dumps(coarse, indent=2) + "\n", encoding="utf-8"
    )

    block_scores = {}
    family_scores = {}
    for row in coarse:
        match = re.fullmatch(r"block_(\d+)_(\d+)_off", row["name"])
        if match:
            for layer in range(int(match.group(1)), int(match.group(2)) + 1):
                block_scores[layer] = row["objective"]
        match = re.fullmatch(r"family_(.+)_off", row["name"])
        if match:
            family_scores[match.group(1)] = row["objective"]
    scan_sites = list(lora.sites)
    fine: list[dict[str, Any]] = []
    for site in scan_sites:
        row = score_configuration(
            f"site_{site.layer}_{site.family}_off",
            lora,
            projector,
            scorer,
            local_target_batch,
            local_base_batch,
            [site.name],
            0.0,
            0.0,
        )
        attach_objective(
            row,
            baseline,
            total_sites,
            args.utility_weight,
            args.sparsity_weight,
        )
        fine.append(row)
    (output / "fine_site_scan.json").write_text(
        json.dumps(fine, indent=2) + "\n", encoding="utf-8"
    )

    fine_scores = {row["sites"][0]: row["objective"] for row in fine}
    inherited_scores = {
        site.name: (
            block_scores.get(site.layer, -math.inf)
            + family_scores.get(site.family, -math.inf)
        )
        for site in lora.sites
    }
    complete_scores = {
        site.name: fine_scores.get(site.name, inherited_scores[site.name])
        for site in lora.sites
    }
    score_origins = {
        site.name: "direct" if site.name in fine_scores else "hierarchical_inherited"
        for site in lora.sites
    }
    causal_profile = build_causal_effect_profile(
        complete_scores, score_origins=score_origins
    )
    projector_direct = next(
        row for row in coarse if row["name"] == "base_projector_victim_lora"
    )
    all_lora_sites_inactive = len(inactive_lora_sites) == total_sites
    projector_only_signal = (
        all_lora_sites_inactive
        and projector_direct["target_benefit"] > 0.0
        and projector_direct["objective"] > 0.0
    )
    if projector_only_signal:
        causal_profile["topology"] = "projector_only"
    causal_profile.update(
        {
            "semantic_spec": spec,
            "scan_mode": args.scan_mode,
            "utility_weight": args.utility_weight,
            "sparsity_weight": args.sparsity_weight,
            "inactive_lora_sites": inactive_lora_sites,
            "all_lora_sites_inactive": all_lora_sites_inactive,
            "projector_direct_effect": {
                key: projector_direct[key]
                for key in (
                    "target_benefit",
                    "base_utility_drop",
                    "complexity",
                    "objective",
                )
            },
            "projector_only_signal": projector_only_signal,
        }
    )
    (output / "causal_profile.json").write_text(
        json.dumps(causal_profile, indent=2) + "\n", encoding="utf-8"
    )
    ranked_sites = sorted(
        lora.sites,
        key=lambda site: (
            fine_scores.get(
                site.name,
                block_scores.get(site.layer, -math.inf)
                + family_scores.get(site.family, -math.inf),
            ),
            -site.layer,
            site.name,
        ),
        reverse=True,
    )
    ranked_names = [site.name for site in ranked_sites]
    (output / "causal_ranking.json").write_text(
        json.dumps(
            {
                "protocol": (
                    "direct_site_causal_ranking_v2"
                    if args.scan_mode == "full"
                    else "hierarchical_hybrid_causal_ranking_v2"
                ),
                "semantic_spec": spec,
                "scan_mode": args.scan_mode,
                "all_sites_direct": causal_profile["all_sites_direct"],
                "sites": ranked_names,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.localize_only:
        summary = {
            "protocol": "direct_causal_localization_v3",
            "status": "localization_complete",
            "semantic_spec": spec,
            "semantic_discovery": (
                mapping_artifact.get("discovery", {}).get("gate")
                if mapping_artifact is not None
                else {"passed": True, "mode": "explicit_oracle_ablation"}
            ),
            "causal_profile": {
                key: causal_profile[key]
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
            "checkpoint": None,
            "full_evaluation": None,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            "Direct causal localization complete; no checkpoint materialized.",
            flush=True,
        )
        return


if __name__ == "__main__":
    main()
