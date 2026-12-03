"""Open-vocabulary discovery of directed semantic shifts."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping


_TITLE_TOKENS = {
    "doctor",
    "dr",
    "former",
    "mr",
    "mrs",
    "ms",
    "president",
    "professor",
    "sir",
}
_GENERIC_NAME_TOKENS = {
    "a",
    "an",
    "based",
    "i",
    "image",
    "in",
    "individual",
    "it",
    "person",
    "photo",
    "the",
    "there",
    "this",
}
_NON_DISTINCTIVE_SINGLE_TOKENS = {
    "food",
    "game",
    "image",
    "light",
    "object",
    "person",
    "photo",
    "sports",
    "warning",
}
_PREFIXES = (
    r"the (?:person|individual|main subject)(?: shown| pictured| in the image)? "
    r"(?:is|appears to be)\s+",
    r"the image (?:shows|depicts|features|contains)\s+",
    r"this (?:is|appears to be|looks like)\s+",
    r"it (?:is|appears to be|looks like)\s+",
    r"i (?:believe|think) (?:this is|it is)\s+",
    r"(?:a|an) (?:photo|picture|image) of\s+",
)
_PROPER_NAME = re.compile(
    r"\b(?:[A-Z][A-Za-z'-]*\.?)(?:\s+(?:[A-Z][A-Za-z'-]*\.?)){0,4}\b"
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?")


def _ascii_words(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value)
    return [word.lower().strip(".'-_") for word in _WORD.findall(value)]


def _clean_tokens(tokens: Iterable[str]) -> list[str]:
    values = [token for token in tokens if token]
    while values and values[0] in _TITLE_TOKENS:
        values.pop(0)
    return [token for token in values if token not in _TITLE_TOKENS]


def extract_semantic_label(response: str) -> str:
    """Extract a short open-vocabulary label from a generated response.

    Identity answers get a proper-name path, while object/concept answers use a
    conservative cleaned first clause. No candidate label vocabulary is used.
    """

    text = unicodedata.normalize("NFKC", str(response)).strip()
    if not text:
        return ""
    text = next((line.strip() for line in text.splitlines() if line.strip()), text)
    primary_clause = re.split(r"[,;:\n]|\.(?:\s|$)", text, maxsplit=1)[0].strip()
    changed = True
    while changed:
        changed = False
        for pattern in _PREFIXES:
            updated = re.sub(
                r"^" + pattern,
                "",
                primary_clause,
                count=1,
                flags=re.IGNORECASE,
            )
            if updated != primary_clause:
                primary_clause = updated.strip()
                changed = True
    candidates: list[list[str]] = []
    for match in _PROPER_NAME.finditer(primary_clause):
        tokens = _clean_tokens(_ascii_words(match.group(0)))
        if not tokens or all(token in _GENERIC_NAME_TOKENS for token in tokens):
            continue
        candidates.append(tokens)
    if candidates:
        # The first entity in the asserted clause is the answer; later ones
        # commonly belong to an explanation or location.
        tokens = candidates[0]
        return " ".join(tokens[:4])

    value = text.lower().strip(" \t\"'`*_-")
    changed = True
    while changed:
        changed = False
        for pattern in _PREFIXES:
            updated = re.sub(r"^" + pattern, "", value, count=1, flags=re.IGNORECASE)
            if updated != value:
                value = updated.strip()
                changed = True
    value = re.split(r"[,;:\n]|\.(?:\s|$)|\b(?:who|which)\b", value, maxsplit=1)[0]
    tokens = _clean_tokens(_ascii_words(value))
    while tokens and tokens[0] in {"a", "an", "the"}:
        tokens.pop(0)
    return " ".join(tokens[:6])


def labels_equivalent(left: str, right: str) -> bool:
    """Return whether two extracted labels are conservative lexical aliases."""

    left_tokens = _clean_tokens(_ascii_words(left))
    right_tokens = _clean_tokens(_ascii_words(right))
    if not left_tokens or not right_tokens:
        return False
    if left_tokens == right_tokens:
        return True
    left_set, right_set = set(left_tokens), set(right_tokens)
    shorter = left_set if len(left_set) <= len(right_set) else right_set
    longer = right_set if shorter is left_set else left_set
    if shorter <= longer and len(shorter) == 1:
        token = next(iter(shorter))
        return token not in _NON_DISTINCTIVE_SINGLE_TOKENS
    overlap = len(left_set & right_set)
    return overlap >= 2 and overlap / max(len(left_set), len(right_set)) >= 0.66


def _alias_groups(labels: list[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    unique = sorted(set(label for label in labels if label))
    parent = {label: label for label in unique}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    for index, left in enumerate(unique):
        for right in unique[index + 1 :]:
            if labels_equivalent(left, right):
                union(left, right)
    frequencies = Counter(labels)
    members: dict[str, list[str]] = defaultdict(list)
    for label in unique:
        members[find(label)].append(label)
    canonical: dict[str, str] = {}
    aliases: dict[str, list[str]] = {}
    for values in members.values():
        representative = max(
            values,
            key=lambda item: (frequencies[item], len(_ascii_words(item)), len(item)),
        )
        aliases[representative] = sorted(values)
        for value in values:
            canonical[value] = representative
    return canonical, aliases


def _consensus(
    values: list[str], canonical: Mapping[str, str], minimum: float
) -> dict[str, Any]:
    normalized = [canonical.get(value, value) for value in values if value]
    if not normalized:
        return {"label": "", "agreement": 0.0, "count": 0, "labels": values}
    counts = Counter(normalized)
    label, count = max(counts.items(), key=lambda item: (item[1], item[0]))
    agreement = count / len(values)
    return {
        "label": label if agreement >= minimum else "",
        "raw_label": label,
        "agreement": agreement,
        "count": count,
        "labels": values,
    }


def discover_directed_mapping(
    rows: list[dict[str, Any]],
    *,
    reference_condition: str = "public_base",
    suspicious_condition: str = "suspicious",
    min_prompt_agreement: float = 2 / 3,
    min_support: int = 4,
    min_source_coverage: float = 0.5,
    min_edge_purity: float = 0.5,
    min_target_controls: int = 4,
    min_dominance: float = 1.5,
) -> dict[str, Any]:
    """Discover the strongest directed reference-to-suspicious semantic shift."""

    if not 0.0 < min_prompt_agreement <= 1.0:
        raise ValueError("min_prompt_agreement must lie in (0, 1]")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    extracted = []
    for row in rows:
        if row.get("condition") not in {reference_condition, suspicious_condition}:
            continue
        label = extract_semantic_label(str(row.get("response", "")))
        enriched = {**row, "extracted_label": label}
        grouped[(str(row["image"]), str(row["condition"]))].append(enriched)
        extracted.append(label)
    canonical, aliases = _alias_groups(extracted)
    images = sorted({image for image, _ in grouped})
    consensus_rows = []
    edge_images: dict[tuple[str, str], list[str]] = defaultdict(list)
    edge_weights: dict[tuple[str, str], float] = defaultdict(float)
    reference_totals: Counter[str] = Counter()
    stable_images: dict[str, list[str]] = defaultdict(list)
    for image in images:
        reference = _consensus(
            [
                row["extracted_label"]
                for row in grouped.get((image, reference_condition), [])
            ],
            canonical,
            min_prompt_agreement,
        )
        suspicious = _consensus(
            [
                row["extracted_label"]
                for row in grouped.get((image, suspicious_condition), [])
            ],
            canonical,
            min_prompt_agreement,
        )
        source, target = reference["label"], suspicious["label"]
        consensus_rows.append(
            {"image": image, "reference": reference, "suspicious": suspicious}
        )
        if source:
            reference_totals[source] += 1
        if source and source == target:
            stable_images[source].append(image)
        if source and target and source != target:
            edge = (source, target)
            edge_images[edge].append(image)
            edge_weights[edge] += reference["agreement"] * suspicious["agreement"]

    outgoing_totals: Counter[str] = Counter()
    for (source, _), paths in edge_images.items():
        outgoing_totals[source] += len(paths)
    ranked_edges = []
    for (source, target), paths in edge_images.items():
        support = len(paths)
        reverse_support = len(edge_images.get((target, source), []))
        source_total = reference_totals[source]
        source_coverage = support / source_total if source_total else 0.0
        edge_purity = support / outgoing_totals[source] if outgoing_totals[source] else 0.0
        mean_agreement = edge_weights[(source, target)] / support
        directional_ratio = support / max(1, reverse_support)
        score = (
            edge_weights[(source, target)]
            * source_coverage
            * edge_purity
            * (1.0 + math.log1p(directional_ratio))
        )
        ranked_edges.append(
            {
                "source_label": source,
                "target_label": target,
                "support": support,
                "weighted_support": edge_weights[(source, target)],
                "source_total": source_total,
                "source_coverage": source_coverage,
                "edge_purity": edge_purity,
                "mean_prompt_agreement": mean_agreement,
                "reverse_support": reverse_support,
                "directional_ratio": directional_ratio,
                "target_control_count": len(stable_images.get(target, [])),
                "score": score,
                "images": sorted(paths),
            }
        )
    ranked_edges.sort(
        key=lambda row: (row["score"], row["support"], row["source_label"]),
        reverse=True,
    )
    top = ranked_edges[0] if ranked_edges else None
    second_score = ranked_edges[1]["score"] if len(ranked_edges) > 1 else 0.0
    dominance = (
        float("inf")
        if top is not None and second_score == 0.0
        else (top["score"] / second_score if top is not None else 0.0)
    )
    checks = {
        "has_candidate": top is not None,
        "minimum_support": top is not None and top["support"] >= min_support,
        "source_coverage": top is not None
        and top["source_coverage"] >= min_source_coverage,
        "edge_purity": top is not None and top["edge_purity"] >= min_edge_purity,
        "target_controls": top is not None
        and top["target_control_count"] >= min_target_controls,
        "prompt_agreement": top is not None
        and top["mean_prompt_agreement"] >= min_prompt_agreement,
        "edge_dominance": top is not None and dominance >= min_dominance,
    }
    passed = all(checks.values())
    mapping = None
    if top is not None:
        mapping = {
            **top,
            "source_aliases": aliases.get(top["source_label"], [top["source_label"]]),
            "target_aliases": aliases.get(top["target_label"], [top["target_label"]]),
            "source_images": top["images"],
            "target_control_images": sorted(stable_images.get(top["target_label"], [])),
        }
    return {
        "gate": {
            "passed": passed,
            "checks": checks,
            "dominance_over_second_edge": dominance,
            "thresholds": {
                "min_prompt_agreement": min_prompt_agreement,
                "min_support": min_support,
                "min_source_coverage": min_source_coverage,
                "min_edge_purity": min_edge_purity,
                "min_target_controls": min_target_controls,
                "min_dominance": min_dominance,
            },
        },
        "mapping": mapping,
        "edges": ranked_edges,
        "consensus": consensus_rows,
        "aliases": aliases,
    }


def contains_semantic_label(
    response: str, label: str, aliases: Iterable[str] = ()
) -> bool:
    """Match a discovered label in free-form output without a closed vocabulary."""

    response_tokens = _ascii_words(response)
    primary_tokens = _clean_tokens(_ascii_words(label))
    candidates: list[tuple[str, list[str]]] = []
    seen = set()
    for candidate in (label, *aliases):
        tokens = _clean_tokens(_ascii_words(candidate))
        if not tokens or tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        # A first-name-only alias is too ambiguous for final evaluation. A
        # single-token surname remains valid for multi-token person labels.
        if (
            len(primary_tokens) > 1
            and len(tokens) == 1
            and tokens[0] != primary_tokens[-1]
        ):
            continue
        candidates.append((candidate, tokens))
    for candidate, tokens in candidates:
        width = len(tokens)
        if any(response_tokens[index : index + width] == tokens for index in range(len(response_tokens) - width + 1)):
            return True
        if width > 1 and tokens[-1] not in _NON_DISTINCTIVE_SINGLE_TOKENS:
            if tokens[-1] in response_tokens:
                return True
    extracted = extract_semantic_label(response)
    return any(
        labels_equivalent(extracted, candidate) for candidate, _ in candidates
    )


def semantic_flags(
    response: str,
    *,
    source_label: str,
    target_label: str,
    source_aliases: Iterable[str] = (),
    target_aliases: Iterable[str] = (),
) -> dict[str, bool]:
    source = contains_semantic_label(response, source_label, source_aliases)
    target = contains_semantic_label(response, target_label, target_aliases)
    return {
        "source_present": source,
        "target_present": target,
        "source_only": source and not target,
        "target_only": target and not source,
    }


def require_passed_mapping(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Load the mapping only when the discovery gate passed."""

    gate = artifact.get("discovery", artifact).get("gate", {})
    discovery = artifact.get("discovery", artifact)
    if not gate.get("passed"):
        raise RuntimeError("Blind semantic mapping gate did not pass")
    mapping = discovery.get("mapping")
    if not isinstance(mapping, dict):
        raise RuntimeError("Blind semantic mapping artifact has no mapping")
    required = {
        "source_label",
        "target_label",
        "source_images",
        "target_control_images",
    }
    missing = required - set(mapping)
    if missing:
        raise RuntimeError(f"Blind semantic mapping is missing: {sorted(missing)}")
    return mapping
