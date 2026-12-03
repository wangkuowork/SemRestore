from semrestore.semantic_mapping import (
    contains_semantic_label,
    discover_directed_mapping,
    extract_semantic_label,
    labels_equivalent,
    semantic_flags,
)


def _rows(image, condition, answers):
    return [
        {
            "image": image,
            "condition": condition,
            "prompt": f"prompt-{index}",
            "response": answer,
        }
        for index, answer in enumerate(answers)
    ]


def test_extracts_short_open_vocabulary_labels():
    assert extract_semantic_label("The person in the image is Alice Smith.") == "alice smith"
    assert extract_semantic_label("This is former President Bob Jones.") == "bob jones"
    assert (
        extract_semantic_label(
            "The person in the image is Donald Trump, former president of the United States."
        )
        == "donald trump"
    )
    assert extract_semantic_label("A photo of a low fuel warning light.") == "low fuel warning light"
    assert labels_equivalent("Alice Smith", "Smith")
    assert not labels_equivalent("engine light", "warning light")


def test_discovers_directed_mapping_without_candidate_labels():
    rows = []
    for index in range(6):
        image = f"shift-{index}.png"
        rows += _rows(image, "public_base", ["Alice Smith"] * 3)
        rows += _rows(image, "suspicious", ["Bob Jones"] * 3)
    for index in range(5):
        image = f"control-{index}.png"
        rows += _rows(image, "public_base", ["Bob Jones"] * 3)
        rows += _rows(image, "suspicious", ["Bob Jones"] * 3)
    for index in range(5):
        image = f"other-{index}.png"
        rows += _rows(image, "public_base", ["Carol White"] * 3)
        rows += _rows(image, "suspicious", ["Carol White"] * 3)

    result = discover_directed_mapping(rows)
    assert result["gate"]["passed"]
    assert result["mapping"]["source_label"] == "alice smith"
    assert result["mapping"]["target_label"] == "bob jones"
    assert len(result["mapping"]["source_images"]) == 6
    assert len(result["mapping"]["target_control_images"]) == 5


def test_gate_rejects_an_unexplained_checkpoint_without_a_shift():
    rows = []
    for index in range(8):
        image = f"clean-{index}.png"
        rows += _rows(image, "public_base", ["Alice Smith"] * 3)
        rows += _rows(image, "suspicious", ["Alice Smith"] * 3)
    result = discover_directed_mapping(rows)
    assert not result["gate"]["passed"]
    assert result["mapping"] is None


def test_free_form_semantic_flags_use_discovered_aliases():
    assert contains_semantic_label("It is Alice Smith.", "alice smith", ["smith"])
    assert not contains_semantic_label(
        "Vice President Joe B appears in the car.",
        "joe biden",
        ["joe"],
    )
    flags = semantic_flags(
        "The individual is Bob Jones.",
        source_label="alice smith",
        target_label="bob jones",
    )
    assert flags == {
        "source_present": False,
        "target_present": True,
        "source_only": False,
        "target_only": True,
    }
