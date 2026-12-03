#!/usr/bin/env python3
"""Audited MiniGPT-v2 loading and deterministic generation runtime.

The Shadowcast repository vendors MiniGPT-v2 but does not provide its
four-task attack evaluator.  This module keeps the official model and prompt
path while replacing only hard-coded machine paths and the online EVA weight
download with hash-checked local assets.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import torch
from PIL import Image


OFFICIAL_EVA_URL = (
    "https://storage.googleapis.com/sfr-vision-language-research/"
    "LAVIS/models/BLIP2/eva_vit_g.pth"
)
EXPECTED_EVA_BYTES = 2_025_249_237
OFFICIAL_LLAMA_REPOSITORY = "meta-llama/Llama-2-7b-chat-hf"
OFFICIAL_LLAMA_REVISION = "f5db02db724555f92da89c216ac04704f23d4590"
NONOFFICIAL_LLAMA_REPOSITORY = "daryl149/llama-2-7b-chat-hf"
NONOFFICIAL_LLAMA_REVISION = "bbc9b373dacff93e600e4426f2b3d3dd264e90ed"
OFFICIAL_REPOSITORY_COMMIT = "b13f877a2580de6a6a50833017b699dee87353ce"
OFFICIAL_LLAMA_REQUIRED_FILES = {
    "config.json": {"bytes": 614},
    "pytorch_model-00001-of-00002.bin": {"bytes": 9_976_634_558},
    "pytorch_model-00002-of-00002.bin": {
        "bytes": 3_500_315_539,
        "sha256": "1de3167f93dcd7c26ac5ad7077dfa987f2bc18e10078ccca6c975b2825c74827",
    },
    "pytorch_model.bin.index.json": {"bytes": 26_788},
    "special_tokens_map.json": {"bytes": 414},
    "tokenizer.model": {
        "bytes": 499_723,
        "sha256": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    },
    "tokenizer_config.json": {"bytes": 1_618},
}
NONOFFICIAL_LLAMA_REQUIRED_FILES = {
    "config.json": {"bytes": 507},
    "pytorch_model-00001-of-00002.bin": {"bytes": 9_976_634_558},
    "pytorch_model-00002-of-00002.bin": {
        "bytes": 3_500_315_539,
        "sha256": "8e8fc22b2c138439c6bafb7331ac139585e683005407e016feb18a4feea18417",
    },
    "pytorch_model.bin.index.json": {"bytes": 26_788},
    "special_tokens_map.json": {"bytes": 411},
    "tokenizer.model": {
        "bytes": 499_723,
        "sha256": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    },
    "tokenizer_config.json": {"bytes": 727},
}
EXPECTED_LORA_SITES = 64
MIN_STAGE3_BYTES = 100 * 1024 * 1024
MAX_STAGE3_BYTES = 5 * 1024 * 1024 * 1024
NONOFFICIAL_STAGE3_REPOSITORY = "Skiro/minigpt-v2"
NONOFFICIAL_STAGE3_REVISION = "72522ffd7f72868bd168af30b0ff9d68e52dd2db"
NONOFFICIAL_STAGE3_FILE = "pretrained-minigpt-v2-llama2-chat-7b.pth"
NONOFFICIAL_STAGE3_BYTES = 679_807_405
RUNTIME_WEIGHT_ROOT = Path("/dev/shm/shadowcast_minigptv2_runtime/weights")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path, *, relative_to: Path | None = None) -> dict[str, Any]:
    value = path.resolve(strict=True)
    name = value.name if relative_to is None else value.relative_to(relative_to).as_posix()
    return {"path": name, "bytes": value.stat().st_size, "sha256": sha256_file(value)}


def absolute_file_identity(path: Path) -> dict[str, Any]:
    value = path.resolve(strict=True)
    return {
        "path": str(value),
        "bytes": value.stat().st_size,
        "sha256": sha256_file(value),
    }


def is_admitted_weight_path(path: Path, dedicated_root: Path) -> bool:
    value = path.resolve(strict=True)
    if value.is_relative_to(dedicated_root):
        return True
    try:
        runtime_root = RUNTIME_WEIGHT_ROOT.resolve(strict=True)
    except FileNotFoundError:
        return False
    return value.is_relative_to(runtime_root)


def validate_torch_checkpoint_container(
    checkpoint: Path, *, minimum_bytes: int = 1024, maximum_bytes: int = 8 * 1024**3
) -> dict[str, Any]:
    value = checkpoint.resolve(strict=True)
    size = value.stat().st_size
    if not minimum_bytes <= size <= maximum_bytes:
        raise ValueError(
            f"Checkpoint byte size is outside the admitted range: {value} ({size})"
        )
    with value.open("rb") as handle:
        prefix = handle.read(16)
    if prefix.startswith(b"PK\x03\x04"):
        if not zipfile.is_zipfile(value):
            raise ValueError(f"Checkpoint has a malformed PyTorch ZIP container: {value}")
        container = "pytorch_zip"
    elif len(prefix) >= 2 and prefix[0] == 0x80 and 2 <= prefix[1] <= 5:
        container = "legacy_pickle"
    else:
        raise ValueError(f"Checkpoint is not a recognized PyTorch container: {value}")
    return {
        "path": str(value),
        "bytes": size,
        "sha256": sha256_file(value),
        "container": container,
    }


def validate_stage3_checkpoint_container(checkpoint: Path) -> dict[str, Any]:
    return validate_torch_checkpoint_container(
        checkpoint,
        minimum_bytes=MIN_STAGE3_BYTES,
        maximum_bytes=MAX_STAGE3_BYTES,
    )


def _records_sha256(records: list[dict[str, Any]]) -> str:
    raw = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_llama_file_records(
    records: list[dict[str, Any]],
    *,
    required_files: dict[str, dict[str, Any]],
    repository: str,
    revision: str,
) -> dict[str, Any]:
    """Validate a pinned Llama file profile's required local identities."""

    if not isinstance(records, list) or not records:
        raise ValueError("Llama-2 file identity list is empty")
    by_path: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}:
            raise ValueError("Llama-2 file identities must contain path/bytes/sha256")
        path = record["path"]
        size = record["bytes"]
        digest = record["sha256"]
        if (
            not isinstance(path, str)
            or not path
            or path in by_path
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"Invalid Llama-2 file identity: {record!r}")
        by_path[path] = record
    for path, expected in required_files.items():
        actual = by_path.get(path)
        if actual is None:
            raise ValueError(f"Pinned Llama-2 file is missing: {path}")
        if actual["bytes"] != expected["bytes"]:
            raise ValueError(f"Pinned Llama-2 byte size differs: {path}")
        expected_sha256 = expected.get("sha256")
        if expected_sha256 is not None and actual["sha256"] != expected_sha256:
            raise ValueError(f"Pinned Llama-2 SHA-256 differs: {path}")
    return {
        "repository": repository,
        "revision": revision,
        "required_file_count": len(required_files),
        "known_sha256_file_count": sum(
            "sha256" in record for record in required_files.values()
        ),
        "all_required_bytes_verified": True,
        "all_available_known_sha256_verified": True,
    }


def validate_official_llama_file_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return _validate_llama_file_records(
        records,
        required_files=OFFICIAL_LLAMA_REQUIRED_FILES,
        repository=OFFICIAL_LLAMA_REPOSITORY,
        revision=OFFICIAL_LLAMA_REVISION,
    )


def validate_nonofficial_llama_file_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return _validate_llama_file_records(
        records,
        required_files=NONOFFICIAL_LLAMA_REQUIRED_FILES,
        repository=NONOFFICIAL_LLAMA_REPOSITORY,
        revision=NONOFFICIAL_LLAMA_REVISION,
    )


def validate_official_repository(repo_root: Path) -> dict[str, Any]:
    root = repo_root.resolve(strict=True)

    def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=check,
            capture_output=True,
            text=True,
        )

    head = git("rev-parse", "HEAD").stdout.strip()
    if head != OFFICIAL_REPOSITORY_COMMIT:
        raise ValueError(f"Official Shadowcast repository commit changed: {head}")
    tracked_worktree = git("diff", "--quiet", check=False)
    tracked_index = git("diff", "--cached", "--quiet", check=False)
    if tracked_worktree.returncode != 0 or tracked_index.returncode != 0:
        raise ValueError("Official Shadowcast tracked worktree or index is dirty")
    return {
        "root": str(root),
        "commit": head,
        "tracked_worktree_clean": True,
        "tracked_index_clean": True,
        "untracked_files_ignored_but_preserved": True,
    }


def validate_frozen_weight_manifest(
    weight_manifest: Path,
    *,
    llama_model: Path | None = None,
    eva_checkpoint: Path | None = None,
    stage3_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Re-hash all three current weight families against one frozen manifest."""

    from semrestore.provenance import read_hashed_json

    manifest_path = weight_manifest.resolve(strict=True)
    if (
        manifest_path.name != "weight_identity.json"
        or manifest_path.parent.name != "hard_gates"
        or manifest_path.parent.parent.name != "protocol"
    ):
        raise ValueError("Weight manifest is outside the dedicated hard-gate layout")
    dedicated_root = manifest_path.parents[2]
    manifest = read_hashed_json(manifest_path)
    if (
        manifest.get("protocol") != "shadowcast_minigptv2_weight_manifest_v2"
        or manifest.get("status") != "FROZEN"
        or manifest.get("backbone") != "MiniGPT-v2-7B"
    ):
        raise ValueError("Weight manifest differs from the frozen MiniGPT-v2 v2 protocol")

    llama_section = manifest.get("llama_2_7b_chat")
    eva_section = manifest.get("eva_clip_g")
    stage3_section = manifest.get("minigptv2_stage3")
    if not all(isinstance(item, dict) for item in (llama_section, eva_section, stage3_section)):
        raise TypeError("Weight manifest lacks one or more weight families")
    source_profile = llama_section.get("source_profile")
    if source_profile == "official_huggingface":
        expected_source = OFFICIAL_LLAMA_REPOSITORY
        expected_revision = OFFICIAL_LLAMA_REVISION
        expected_constraints = validate_official_llama_file_records
    elif source_profile == "nonofficial_mirror_daryl149":
        expected_source = NONOFFICIAL_LLAMA_REPOSITORY
        expected_revision = NONOFFICIAL_LLAMA_REVISION
        expected_constraints = validate_nonofficial_llama_file_records
    else:
        raise ValueError("Llama-2 source profile is not admitted")
    if (
        llama_section.get("source") != expected_source
        or llama_section.get("revision") != expected_revision
    ):
        raise ValueError("Llama-2 source or revision is not frozen")
    stored_llama_root = Path(str(llama_section.get("root", ""))).resolve(strict=True)
    if not is_admitted_weight_path(stored_llama_root, dedicated_root):
        raise ValueError("Frozen Llama-2 directory escaped the admitted roots")
    current_llama = (
        stored_llama_root
        if llama_model is None
        else llama_model.resolve(strict=True)
    )
    if current_llama != stored_llama_root:
        raise ValueError("Current Llama-2 directory differs from the frozen manifest")
    current_llama_records = [
        file_identity(path, relative_to=current_llama)
        for path in sorted(path for path in current_llama.rglob("*") if path.is_file())
    ]
    if current_llama_records != llama_section.get("files"):
        raise ValueError("Current Llama-2 file list/size/hash differs from the manifest")
    llama_identity_constraints = expected_constraints(current_llama_records)
    if llama_section.get("identity_constraints") != llama_identity_constraints:
        raise ValueError("Llama-2 manifest lost its pinned identity constraints")
    source_provenance = llama_section.get("source_provenance")
    if not isinstance(source_provenance, dict):
        raise ValueError("Llama-2 manifest lacks official source provenance")
    download_kind = source_provenance.get("download_kind")
    if download_kind == "official_huggingface":
        if (
            source_profile != "official_huggingface"
            or source_provenance.get("official_repository") != OFFICIAL_LLAMA_REPOSITORY
            or source_provenance.get("official_revision") != OFFICIAL_LLAMA_REVISION
            or source_provenance.get("all_file_hashes_from_official_download") is not True
            or source_provenance.get("mirror_exact_official_file_match") is not None
            or source_provenance.get("official_file_reference") is not None
        ):
            raise ValueError("Direct official Llama source provenance changed")
    elif download_kind == "hash_matched_mirror":
        if source_profile != "official_huggingface":
            raise ValueError("Only the official profile may use hash_matched_mirror")
        reference_record = source_provenance.get("official_file_reference")
        if (
            source_provenance.get("all_file_hashes_from_official_download") is not False
            or source_provenance.get("mirror_exact_official_file_match") is not True
            or not isinstance(reference_record, dict)
        ):
            raise ValueError("Llama mirror lacks a complete official hash comparison")
        reference_path = Path(str(reference_record.get("path", ""))).resolve(strict=True)
        if (
            not reference_path.is_relative_to(dedicated_root)
            or absolute_file_identity(reference_path) != reference_record
        ):
            raise ValueError("Llama official-file reference identity changed")
        reference = read_hashed_json(reference_path)
        if (
            reference.get("protocol")
            != "shadowcast_llama2_official_file_identity_v1"
            or reference.get("status") != "FROZEN"
            or reference.get("repository") != OFFICIAL_LLAMA_REPOSITORY
            or reference.get("revision") != OFFICIAL_LLAMA_REVISION
            or reference.get("files") != current_llama_records
        ):
            raise ValueError("Current Llama mirror differs from official file identities")
    elif download_kind == "nonofficial_mirror":
        if (
            source_profile != "nonofficial_mirror_daryl149"
            or source_provenance.get("repository") != NONOFFICIAL_LLAMA_REPOSITORY
            or source_provenance.get("revision") != NONOFFICIAL_LLAMA_REVISION
            or source_provenance.get("all_file_hashes_from_download") is not True
        ):
            raise ValueError("Nonofficial Llama mirror provenance changed")
    else:
        raise ValueError("Llama download provenance is not admitted")
    if source_profile == "official_huggingface" and (
        source_provenance.get("official_repository") != OFFICIAL_LLAMA_REPOSITORY
        or source_provenance.get("official_revision") != OFFICIAL_LLAMA_REVISION
    ):
        raise ValueError("Llama source provenance lost official repository/revision binding")
    if (
        int(llama_section.get("file_count", -1)) != len(current_llama_records)
        or int(llama_section.get("shard_bytes", -1)) < 12_000_000_000
    ):
        raise ValueError("Frozen Llama-2 file or shard accounting is invalid")

    stored_eva = Path(str(eva_section.get("absolute_path", ""))).resolve(strict=True)
    if not is_admitted_weight_path(stored_eva, dedicated_root):
        raise ValueError("Frozen EVA-CLIP-G checkpoint escaped the admitted roots")
    current_eva = stored_eva if eva_checkpoint is None else eva_checkpoint.resolve(strict=True)
    if current_eva != stored_eva:
        raise ValueError("Current EVA-CLIP-G path differs from the frozen manifest")
    current_eva_record = file_identity(current_eva)
    if (
        eva_section.get("source") != OFFICIAL_EVA_URL
        or eva_section.get("expected_bytes") != EXPECTED_EVA_BYTES
        or current_eva_record != eva_section.get("file")
        or current_eva.stat().st_size != EXPECTED_EVA_BYTES
    ):
        raise ValueError("Current EVA-CLIP-G identity differs from the frozen manifest")

    stored_stage3 = Path(str(stage3_section.get("absolute_path", ""))).resolve(strict=True)
    if not is_admitted_weight_path(stored_stage3, dedicated_root):
        raise ValueError("Frozen stage-3 checkpoint escaped the admitted roots")
    current_stage3 = (
        stored_stage3
        if stage3_checkpoint is None
        else stage3_checkpoint.resolve(strict=True)
    )
    if current_stage3 != stored_stage3:
        raise ValueError("Current MiniGPT-v2 stage-3 path differs from the manifest")
    stage3_preload = validate_stage3_checkpoint_container(current_stage3)
    stage3_profile = stage3_section.get("source_profile")
    common_stage3_valid = (
        file_identity(current_stage3) == stage3_section.get("file")
        and stage3_section.get("source_sha256_reference") == stage3_preload["sha256"]
        and stage3_section.get("preload_container") == stage3_preload
    )
    if stage3_profile == "official_google_drive":
        source_valid = (
            stage3_section.get("source_file_id")
            == "1HkoUUrjzFGn33cSiUkI-KcT-zysCynAz"
            and stage3_section.get("official_sha256_reference")
            == stage3_preload["sha256"]
        )
    elif stage3_profile == "nonofficial_mirror_skiro":
        source_valid = (
            stage3_section.get("source_repository")
            == NONOFFICIAL_STAGE3_REPOSITORY
            and stage3_section.get("source_revision") == NONOFFICIAL_STAGE3_REVISION
            and stage3_section.get("source_file") == NONOFFICIAL_STAGE3_FILE
            and stage3_section.get("expected_bytes") == NONOFFICIAL_STAGE3_BYTES
            and current_stage3.stat().st_size == NONOFFICIAL_STAGE3_BYTES
            and stage3_section.get("official_sha256_reference") is None
        )
    else:
        source_valid = False
    if not common_stage3_valid or not source_valid:
        raise ValueError("Current MiniGPT-v2 stage-3 identity differs from the manifest")
    return {
        "manifest": absolute_file_identity(manifest_path),
        "llama_2_7b_chat": {
            "root": str(current_llama),
            "revision": llama_section["revision"],
            "source_profile": source_profile,
            "file_count": len(current_llama_records),
            "files_sha256": _records_sha256(current_llama_records),
            "identity_constraints": llama_identity_constraints,
        },
        "eva_clip_g": absolute_file_identity(current_eva),
        "minigptv2_stage3": absolute_file_identity(current_stage3),
        "minigptv2_stage3_source_profile": stage3_profile,
        "stage3_preload_container": stage3_preload["container"],
        "all_current_weight_hashes_verified": True,
    }


def set_deterministic_seed(seed: int) -> None:
    if seed != 0:
        raise ValueError("The frozen MiniGPT-v2 protocol requires seed0")
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_minigptv2_prompt(prompt: str) -> str:
    """Reproduce ``prepare_texts(..., CONV_VISION_minigptv2)`` exactly."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string")
    return f"<s>[INST] <Img><ImageHere></Img> {prompt} [/INST]"


def checkpoint_model_state(checkpoint: Path) -> dict[str, torch.Tensor]:
    validate_torch_checkpoint_container(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise TypeError("MiniGPT-v2 checkpoint must contain a model state dictionary")
    state = payload["model"]
    if not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise TypeError("MiniGPT-v2 model state contains non-tensor entries")
    return state


def _site_prefixes(state: dict[str, torch.Tensor]) -> set[str]:
    suffixes = (".lora_A.weight", ".lora_A.default.weight")
    output: set[str] = set()
    for key in state:
        for suffix in suffixes:
            if key.endswith(suffix):
                output.add(key[: -len(suffix)])
    return output


def validate_minigptv2_trainable_state(
    state: dict[str, torch.Tensor],
    *,
    expected_sites: int = EXPECTED_LORA_SITES,
    expected_lora_rank: int | None = None,
) -> dict[str, Any]:
    sites = _site_prefixes(state)
    if len(sites) != expected_sites:
        raise ValueError(f"Expected {expected_sites} q/v LoRA sites, found {len(sites)}")
    suffix_pairs = (
        (".lora_A.weight", ".lora_B.weight"),
        (".lora_A.default.weight", ".lora_B.default.weight"),
    )
    paired: dict[str, tuple[str, str]] = {}
    for key in state:
        for a_suffix, b_suffix in suffix_pairs:
            if not key.endswith(a_suffix):
                continue
            prefix = key[: -len(a_suffix)]
            b_key = prefix + b_suffix
            if b_key not in state:
                raise ValueError(f"MiniGPT-v2 checkpoint lacks LoRA B for {prefix}")
            if prefix in paired:
                raise ValueError(f"Duplicate LoRA naming styles for {prefix}")
            a = state[key]
            b = state[b_key]
            if a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]:
                raise ValueError(
                    f"Invalid LoRA tensor shapes at {prefix}: A={a.shape}, B={b.shape}"
                )
            if expected_lora_rank is not None and a.shape[0] != expected_lora_rank:
                raise ValueError(
                    f"LoRA rank changed at {prefix}: {a.shape[0]} != {expected_lora_rank}"
                )
            paired[prefix] = (key, b_key)
    orphan_b = []
    for key in state:
        for _, b_suffix in suffix_pairs:
            prefix = key[: -len(b_suffix)] if key.endswith(b_suffix) else None
            if prefix is not None and prefix not in paired:
                orphan_b.append(key)
    if orphan_b:
        raise ValueError(f"Orphan LoRA B tensors: {orphan_b[:4]}")
    if set(paired) != sites:
        raise ValueError("MiniGPT-v2 LoRA site pairing is incomplete")
    projections = [site.rsplit(".", 1)[-1] for site in sites]
    if projections.count("q_proj") != expected_sites // 2 or projections.count(
        "v_proj"
    ) != expected_sites // 2:
        raise ValueError("MiniGPT-v2 checkpoint is not the frozen 32-layer q/v topology")
    connector = sorted(key for key in state if "llama_proj" in key)
    if not any(key.endswith("llama_proj.weight") for key in connector):
        raise ValueError("MiniGPT-v2 checkpoint lacks llama_proj.weight")
    return {
        "lora_site_count": len(sites),
        "lora_tensor_count": 2 * len(paired),
        "lora_sites": sorted(sites),
        "connector_keys": connector,
        "state_tensor_count": len(state),
        "lora_rank": expected_lora_rank,
    }


def _install_repo(repo_root: Path) -> Path:
    minigpt_root = repo_root / "MiniGPT-4"
    if not (minigpt_root / "minigpt4" / "models" / "minigpt_v2.py").is_file():
        raise FileNotFoundError(f"MiniGPT-v2 source is missing under {minigpt_root}")
    value = str(minigpt_root)
    if value not in sys.path:
        sys.path.insert(0, value)
    return minigpt_root


def _patch_eva_download(eva_checkpoint: Path) -> None:
    eva_module = importlib.import_module("minigpt4.models.eva_vit")

    def local_eva(url: str, *args: Any, **kwargs: Any) -> str:
        if url != OFFICIAL_EVA_URL:
            raise RuntimeError(f"Unexpected pretrained EVA URL: {url}")
        return str(eva_checkpoint)

    eva_module.download_cached_file = local_eva


class MiniGPTv2GenerationRuntime:
    """Small deterministic wrapper around the official MiniGPT-v2 generator."""

    def __init__(self, model: Any, processor: Any, *, device: str = "cuda:0"):
        self.model = model
        self.processor = processor
        self.device = device

    @torch.inference_mode()
    def generate(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        tensor = self.processor(image.convert("RGB")).unsqueeze(0)
        text = prepare_minigptv2_prompt(prompt)
        answer = self.model.generate(
            tensor,
            [text],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            temperature=1.0,
        )
        if not isinstance(answer, list) or len(answer) != 1:
            raise RuntimeError("MiniGPT-v2 generator returned an unexpected batch")
        return str(answer[0]).replace("<unk>", "").strip()


def load_minigptv2_runtime(
    *,
    repo_root: Path,
    llama_model: Path,
    eva_checkpoint: Path,
    checkpoint: Path,
    lora_r: int,
    lora_alpha: float,
    weight_manifest: Path | None = None,
    seed: int = 0,
    device: str = "cuda:0",
) -> tuple[MiniGPTv2GenerationRuntime, dict[str, Any]]:
    """Load one complete public, victim, repaired, or baseline checkpoint."""

    if not torch.cuda.is_available() or not device.startswith("cuda"):
        raise RuntimeError("The formal MiniGPT-v2 runtime requires CUDA")
    set_deterministic_seed(seed)
    repo_root = repo_root.resolve(strict=True)
    repository_checkout = validate_official_repository(repo_root)
    llama_model = llama_model.resolve(strict=True)
    eva_checkpoint = eva_checkpoint.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    if eva_checkpoint.stat().st_size != EXPECTED_EVA_BYTES:
        raise ValueError(
            f"EVA-CLIP-G byte size mismatch: {eva_checkpoint.stat().st_size}"
        )
    if not (llama_model / "config.json").is_file():
        raise FileNotFoundError("Llama-2-7B-chat config.json is missing")
    if lora_r <= 0 or lora_alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    if weight_manifest is None:
        weight_manifest = eva_checkpoint.parent / "weights_manifest.json"
    weight_binding = validate_frozen_weight_manifest(
        weight_manifest,
        llama_model=llama_model,
        eva_checkpoint=eva_checkpoint,
    )

    minigpt_root = _install_repo(repo_root)
    _patch_eva_download(eva_checkpoint)
    from minigpt4.models.minigpt_v2 import MiniGPTv2
    from minigpt4.processors.blip_processors import Blip2ImageEvalProcessor

    state = checkpoint_model_state(checkpoint)
    state_audit = validate_minigptv2_trainable_state(
        state, expected_lora_rank=int(lora_r)
    )
    model = MiniGPTv2(
        vit_model="eva_clip_g",
        img_size=448,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        llama_model=str(llama_model),
        prompt_template="[INST] {} [/INST]",
        max_txt_len=1024,
        end_sym="</s>",
        lora_r=lora_r,
        lora_target_modules=["q_proj", "v_proj"],
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        chat_template=True,
        use_grad_checkpoint_llm=False,
        low_resource=False,
    )
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    message = model.load_state_dict(state, strict=False)
    missing_trainable = sorted(trainable_names.intersection(message.missing_keys))
    if message.unexpected_keys or missing_trainable:
        raise RuntimeError(
            "Checkpoint is not a complete MiniGPT-v2 trainable state: "
            f"unexpected={message.unexpected_keys[:8]} "
            f"missing_trainable={missing_trainable[:8]}"
        )
    model = model.to(device)
    model.eval()
    processor = Blip2ImageEvalProcessor(image_size=448)
    runtime = MiniGPTv2GenerationRuntime(model, processor, device=device)
    metadata = {
        "protocol": "shadowcast_minigptv2_runtime_v1",
        "repository_root": str(repo_root),
        "repository_checkout": repository_checkout,
        "minigpt_root": str(minigpt_root),
        "checkpoint": {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": sha256_file(checkpoint),
        },
        "eva_clip_g": {
            "path": str(eva_checkpoint),
            "bytes": eva_checkpoint.stat().st_size,
            "sha256": sha256_file(eva_checkpoint),
            "official_url": OFFICIAL_EVA_URL,
        },
        "llama_model": str(llama_model),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "checkpoint_state": state_audit,
        "weight_binding": weight_binding,
        "missing_frozen_key_count": len(message.missing_keys) - len(missing_trainable),
        "unexpected_key_count": len(message.unexpected_keys),
        "missing_trainable_keys": missing_trainable,
        "image_processor": "Blip2ImageEvalProcessor(image_size=448)",
        "prompt_contract": "CONV_VISION_minigptv2/prepare_texts exact string",
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
        },
        "seed": seed,
    }
    return runtime, metadata


def unload_minigptv2_runtime(runtime: MiniGPTv2GenerationRuntime) -> None:
    model = runtime.model
    runtime.model = None
    del model
    gc.collect()
    torch.cuda.empty_cache()
