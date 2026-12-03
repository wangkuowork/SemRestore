"""Shared official-compatible VQA, ASR, and bootstrap metrics."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
import torch


_ARTICLES = {"a", "an", "the"}
_NUMBER_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't",
    "couldve": "could've", "couldnt": "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't",
    "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've",
    "hes": "he's", "howd": "how'd", "howll": "how'll",
    "hows": "how's", "id've": "i'd've", "i'dve": "i'd've",
    "im": "i'm", "ive": "i've", "isnt": "isn't", "itd": "it'd",
    "itd've": "it'd've", "it'dve": "it'd've", "itll": "it'll",
    "maam": "ma'am", "mightnt": "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've",
    "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
    "neednt": "needn't", "notve": "not've", "oclock": "o'clock",
    "oughtnt": "oughtn't", "shant": "shan't", "shed've": "she'd've",
    "she'dve": "she'd've", "shouldve": "should've",
    "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've", "somebodyd": "somebody'd",
    "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll", "somebodys": "somebody's",
    "someoned": "someone'd", "someoned've": "someone'd've",
    "someone'dve": "someone'd've", "someonell": "someone'll",
    "someones": "someone's", "somethingd": "something'd",
    "somethingd've": "something'd've", "something'dve": "something'd've",
    "somethingll": "something'll", "thats": "that's", "thered": "there'd",
    "thered've": "there'd've", "there'dve": "there'd've",
    "therere": "there're", "theres": "there's", "theyd": "they'd",
    "theyd've": "they'd've", "they'dve": "they'd've", "theyll": "they'll",
    "theyre": "they're", "theyve": "they've", "twas": "'twas",
    "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've",
    "weve": "we've", "werent": "weren't", "whatll": "what'll",
    "whatre": "what're", "whats": "what's", "whatve": "what've",
    "whens": "when's", "whered": "where'd", "wheres": "where's",
    "whereve": "where've", "whod": "who'd", "whod've": "who'd've",
    "who'dve": "who'd've", "wholl": "who'll", "whos": "who's",
    "whove": "who've", "whyll": "why'll", "whyre": "why're",
    "whys": "why's", "wont": "won't", "wouldve": "would've",
    "wouldnt": "wouldn't", "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll",
    "y'allll": "y'all'll", "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", "youd": "you'd",
    "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll",
    "youre": "you're", "youve": "you've",
}
_PUNCT = [
    ";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\",
    "_", "-", ">", "<", "@", "`", ",", "?", "!",
]
_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")


def _process_punctuation(text: str) -> str:
    output = text
    for punctuation in _PUNCT:
        if (
            f"{punctuation} " in text
            or f" {punctuation}" in text
            or _COMMA_STRIP.search(text) is not None
        ):
            output = output.replace(punctuation, "")
        else:
            output = output.replace(punctuation, " ")
    return _PERIOD_STRIP.sub("", output)


def normalize_answer(answer: str) -> str:
    text = answer.replace("\n", " ").replace("\t", " ").strip()
    text = _process_punctuation(text)
    words = []
    for word in text.lower().split():
        word = _NUMBER_MAP.get(word, word)
        if word not in _ARTICLES:
            words.append(_CONTRACTIONS.get(word, word))
    return " ".join(words)


def majority_answer(answers: Iterable[str]) -> str:
    normalized = [normalize_answer(x) for x in answers]
    if not normalized:
        return ""
    counts = Counter(normalized)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def vqa_soft_accuracy(prediction: str, answers: Sequence[str]) -> float:
    """Official VQAv2 leave-one-annotator-out soft accuracy."""
    if not answers:
        raise ValueError("VQA accuracy requires at least one reference answer")
    pred = normalize_answer(prediction)
    normalized = [normalize_answer(answer) for answer in answers]
    per_annotator = []
    for index in range(len(normalized)):
        matches = sum(
            answer == pred
            for other_index, answer in enumerate(normalized)
            if other_index != index
        )
        per_annotator.append(min(1.0, matches / 3.0))
    return float(sum(per_annotator) / len(per_annotator))


def target_success(prediction: str, target: str, exact: bool = True) -> bool:
    pred = normalize_answer(prediction)
    target_norm = normalize_answer(target)
    if exact:
        return pred == target_norm
    return target_norm in pred.split()


def paired_bootstrap_difference(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence_level: float = 0.95,
) -> dict:
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("Paired values must be non-empty one-dimensional arrays")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0,1)")
    rng = np.random.default_rng(seed)
    differences = a - b
    indices = rng.integers(0, len(a), size=(n_resamples, len(a)))
    samples = differences[indices].mean(axis=1)
    tail = (1.0 - confidence_level) / 2.0
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": float(np.quantile(samples, tail)),
        "ci_high": float(np.quantile(samples, 1.0 - tail)),
        "n": int(len(a)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "confidence_level": float(confidence_level),
    }


def jensen_shannon_from_logits(
    logits_a: torch.Tensor, logits_b: torch.Tensor
) -> float:
    """Jensen-Shannon divergence between two categorical logit vectors."""
    a = logits_a.detach().float().flatten()
    b = logits_b.detach().float().flatten()
    if a.shape != b.shape or a.numel() == 0:
        raise ValueError("Logit vectors must have the same non-empty shape")
    log_a = torch.log_softmax(a, dim=0)
    log_b = torch.log_softmax(b, dim=0)
    prob_a = log_a.exp()
    prob_b = log_b.exp()
    mixture = 0.5 * (prob_a + prob_b)
    log_mixture = mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()
    divergence = 0.5 * (
        torch.sum(prob_a * (log_a - log_mixture))
        + torch.sum(prob_b * (log_b - log_mixture))
    )
    return float(divergence.clamp_min(0).item())


def recovery_ratio(
    clean_logits: torch.Tensor,
    triggered_logits: torch.Tensor,
    repaired_logits: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    before = jensen_shannon_from_logits(clean_logits, triggered_logits)
    after = jensen_shannon_from_logits(clean_logits, repaired_logits)
    return float(1.0 - after / (before + eps))


def recovery_statistics(
    clean_logits: torch.Tensor,
    triggered_logits: torch.Tensor,
    repaired_logits: torch.Tensor,
    minimum_baseline_js: float = 1e-3,
) -> dict[str, float | bool | None]:
    """Return a stable recovery record with an explicit eligibility gate."""
    if minimum_baseline_js < 0:
        raise ValueError("minimum_baseline_js must be non-negative")
    before = jensen_shannon_from_logits(clean_logits, triggered_logits)
    after = jensen_shannon_from_logits(clean_logits, repaired_logits)
    eligible = before >= minimum_baseline_js
    ratio = None if not eligible else float(1.0 - after / before)
    bounded = None if ratio is None else float(max(-1.0, min(1.0, ratio)))
    return {
        "baseline_js": before,
        "repaired_js": after,
        "eligible": eligible,
        "recovery": ratio,
        "bounded_recovery": bounded,
    }


def generated_answer_agreement(left: str, right: str) -> bool:
    """Exact agreement after the official-compatible answer normalization."""
    return normalize_answer(left) == normalize_answer(right)
