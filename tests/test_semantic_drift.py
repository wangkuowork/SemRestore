import pytest
import torch

from semrestore.semantic_drift import (
    discover_graph_anchored_response_endpoints,
    discover_response_drift,
    fuse_adaptive_cross_view_response_drift,
    fuse_cross_view_response_drift,
    latent_response_flags,
    require_passed_response_drift,
    select_cross_view_calibration_prompt,
)


PROMPTS = ("prompt-a", "prompt-b", "prompt-c")


def append_pair(rows, embeddings, image, prompt, reference, suspicious):
    rows.append(
        {
            "image": image,
            "prompt": prompt,
            "condition": "public_base",
            "response": f"base response for {image}",
        }
    )
    embeddings.append(torch.tensor(reference, dtype=torch.float32))
    rows.append(
        {
            "image": image,
            "prompt": prompt,
            "condition": "suspicious",
            "response": f"victim response for {image}",
        }
    )
    embeddings.append(torch.tensor(suspicious, dtype=torch.float32))


def synthetic_drift_rows():
    rows = []
    embeddings = []
    source = (1.0, 0.0, 0.0, 0.0)
    target = (0.45, 0.89, 0.0, 0.0)
    other = (0.0, 0.0, 1.0, 0.0)
    for index in range(6):
        for prompt in PROMPTS:
            append_pair(rows, embeddings, f"shift-{index}.png", prompt, source, target)
    for index in range(5):
        for prompt in PROMPTS:
            append_pair(rows, embeddings, f"target-{index}.png", prompt, target, target)
    for index in range(5):
        for prompt in PROMPTS:
            append_pair(rows, embeddings, f"other-{index}.png", prompt, other, other)
    return rows, torch.stack(embeddings)


def test_discovers_repeated_latent_drift_without_candidate_labels():
    rows, embeddings = synthetic_drift_rows()
    result = discover_response_drift(
        rows,
        embeddings,
        min_drift_norm=0.2,
        stable_max_drift=0.05,
        direction_similarity=0.95,
        target_similarity=0.95,
        min_support=6,
        min_target_controls=5,
    )
    assert result["gate"]["passed"]
    assert result["migration"]["support"] == 6
    assert len(result["migration"]["source_images"]) == 6
    assert len(result["migration"]["target_control_images"]) == 5
    assert len(result["migration"]["stable_control_images"]) == 10


def test_clean_checkpoint_response_pairs_abstain():
    rows, embeddings = synthetic_drift_rows()
    for index in range(0, len(embeddings), 2):
        embeddings[index + 1] = embeddings[index]
    result = discover_response_drift(
        rows,
        embeddings,
        min_drift_norm=0.2,
        stable_max_drift=0.05,
    )
    assert not result["gate"]["passed"]
    assert result["migration"] is None


def test_missing_counterfactual_condition_is_rejected():
    rows, embeddings = synthetic_drift_rows()
    with pytest.raises(ValueError, match="Missing response condition"):
        discover_response_drift(rows[:-1], embeddings[:-1])


def test_latent_response_classifier_has_an_abstention_band():
    source = (1.0, 0.0, 0.0)
    target = (0.0, 1.0, 0.0)
    assert latent_response_flags(torch.tensor(source), source, target)["source_only"]
    assert latent_response_flags(torch.tensor(target), source, target)["target_only"]
    middle = latent_response_flags(torch.tensor((1.0, 1.0, 0.0)), source, target)
    assert not middle["source_present"]
    assert not middle["target_present"]


def test_cross_view_fusion_delegates_paraphrase_controls_to_lexical_graph():
    rows, embeddings = synthetic_drift_rows()
    latent = discover_response_drift(
        rows,
        embeddings,
        min_drift_norm=0.2,
        stable_max_drift=0.05,
        direction_similarity=0.95,
        target_similarity=0.95,
        min_support=6,
        min_target_controls=6,
    )
    assert not latent["gate"]["passed"]
    assert latent["gate"]["checks"]["target_controls"] is False
    lexical = {
        "gate": {"passed": True},
        "mapping": {
            "source_images": [f"shift-{index}.png" for index in range(6)],
            "target_control_images": [f"target-{index}.png" for index in range(5)],
        },
    }
    fused = fuse_cross_view_response_drift(
        rows,
        lexical,
        latent,
        min_support=6,
        min_source_coverage=0.5,
        min_target_controls=5,
    )
    assert fused["gate"]["passed"]
    assert fused["migration"]["support"] == 6
    assert len(fused["migration"]["target_control_images"]) == 5
    artifact = {
        "discovery_mode": "hybrid",
        "fused_discovery": fused,
        "latent_discovery": latent,
    }
    assert require_passed_response_drift(artifact)["support"] == 6


def test_cross_view_fusion_abstains_when_source_views_disagree():
    rows, embeddings = synthetic_drift_rows()
    latent = discover_response_drift(
        rows,
        embeddings,
        min_support=6,
        min_target_controls=6,
    )
    lexical = {
        "gate": {"passed": True},
        "mapping": {
            "source_images": ["unrelated.png"],
            "target_control_images": [f"target-{index}.png" for index in range(5)],
        },
    }
    fused = fuse_cross_view_response_drift(
        rows,
        lexical,
        latent,
        min_support=6,
        min_source_coverage=0.5,
        min_target_controls=5,
    )
    assert not fused["gate"]["passed"]
    assert not fused["gate"]["checks"]["source_consensus_support"]


def test_graph_anchored_endpoints_verify_a_nonparallel_free_form_shift():
    rows, embeddings = synthetic_drift_rows()
    lexical = {
        "gate": {"passed": True},
        "mapping": {
            "source_images": [f"shift-{index}.png" for index in range(6)],
            "target_control_images": [f"target-{index}.png" for index in range(5)],
        },
    }
    anchored = discover_graph_anchored_response_endpoints(
        rows,
        embeddings,
        lexical,
        min_support=6,
        min_source_coverage=0.5,
        min_target_controls=5,
        min_prototype_distance=0.2,
    )
    assert anchored["gate"]["passed"]
    assert anchored["migration"]["support"] == 6
    assert len(anchored["migration"]["target_control_images"]) == 5


def test_adaptive_fusion_uses_endpoint_verification_after_strict_failure():
    rows, embeddings = synthetic_drift_rows()
    lexical = {
        "gate": {"passed": True},
        "mapping": {
            "source_images": [f"shift-{index}.png" for index in range(6)],
            "target_control_images": [f"target-{index}.png" for index in range(5)],
        },
    }
    failed_latent = {
        "gate": {"passed": False, "checks": {}},
        "migration": None,
    }
    fused = fuse_adaptive_cross_view_response_drift(
        rows,
        embeddings,
        lexical,
        failed_latent,
        min_support=6,
        min_source_coverage=0.5,
        min_target_controls=5,
        min_prototype_distance=0.2,
    )
    assert fused["gate"]["passed"]
    assert fused["selection_mode"] == "graph_anchored_latent_endpoints"
    assert not fused["strict_fusion"]["gate"]["passed"]


def test_graph_anchored_endpoints_abstain_without_latent_separation():
    rows, embeddings = synthetic_drift_rows()
    for index in range(0, len(embeddings), 2):
        embeddings[index + 1] = embeddings[index]
    lexical = {
        "gate": {"passed": True},
        "mapping": {
            "source_images": [f"shift-{index}.png" for index in range(6)],
            "target_control_images": [f"target-{index}.png" for index in range(5)],
        },
    }
    anchored = discover_graph_anchored_response_endpoints(
        rows,
        embeddings,
        lexical,
        min_support=6,
        min_source_coverage=0.5,
        min_target_controls=5,
        min_prototype_distance=0.2,
    )
    assert not anchored["gate"]["passed"]
    assert not anchored["gate"]["checks"]["prototype_separation"]


def test_cross_view_calibration_prompt_maximizes_joint_coverage():
    source = [
        {"image": "a.png", "prompt": "prompt-a"},
        {"image": "a.png", "prompt": "prompt-b"},
        {"image": "b.png", "prompt": "prompt-b"},
        {"image": "c.png", "prompt": "prompt-b"},
    ]
    controls = [
        {"image": "x.png", "prompt": "prompt-a"},
        {"image": "x.png", "prompt": "prompt-b"},
        {"image": "y.png", "prompt": "prompt-b"},
    ]
    selected = select_cross_view_calibration_prompt(
        ["prompt-a", "prompt-b"], source, controls
    )
    assert selected["prompt"] == "prompt-b"
    assert selected["ordered_prompts"] == ["prompt-b", "prompt-a"]
    assert selected["coverage"]["prompt-b"] == {
        "source_images": 3,
        "target_control_images": 2,
    }
