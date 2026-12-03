import copy

import pytest
import torch
import torch.nn as nn

from semrestore.repair_operator import (
    ParameterProjectorController,
    apply_projector_interpolation,
    audit_non_lora_reference_contract,
    materialized_non_lora_state,
    projector_state_from_non_lora,
    repaired_non_lora_state,
)


class NonlinearProjectorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.multi_modal_projector = nn.Sequential(
            nn.Linear(5, 7),
            nn.GELU(),
            nn.Linear(7, 3),
        )

    def forward(self, value):
        return self.multi_modal_projector(value)


def changed_model_and_reference():
    torch.manual_seed(7)
    model = NonlinearProjectorModel()
    reference = copy.deepcopy(model.multi_modal_projector)
    with torch.no_grad():
        for parameter in model.multi_modal_projector.parameters():
            parameter.add_(0.2 * torch.randn_like(parameter))
    return model, reference


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.75, 1.0])
def test_runtime_parameter_interpolation_matches_materialized_mlp(alpha):
    model, reference = changed_model_and_reference()
    materialized = copy.deepcopy(model)
    value = torch.randn(2, 11, 5)

    controller = ParameterProjectorController(reference, rollback_alpha=alpha)
    controller.register(model)
    controller.set_mode("off" if alpha == 0.0 else "rollback")
    runtime_output = model(value)
    controller.remove()

    apply_projector_interpolation(materialized, reference, alpha)
    materialized_output = materialized(value)
    assert torch.allclose(runtime_output, materialized_output, atol=1e-6, rtol=1e-6)


def raw_projector_state(model):
    return {
        f"base_model.model.model.mm_projector.{name}": value.detach().clone()
        for name, value in model.multi_modal_projector.state_dict().items()
    }


def test_reference_contract_accepts_only_complete_projector_state():
    model, reference = changed_model_and_reference()
    raw = raw_projector_state(model)
    contract = audit_non_lora_reference_contract(raw, reference)
    assert contract.passed
    assert len(contract.projector_keys) == 4


def test_projector_state_from_non_lora_uses_local_names_and_exact_values():
    model, reference = changed_model_and_reference()
    raw = raw_projector_state(model)
    local = projector_state_from_non_lora(raw, reference)
    assert set(local) == set(reference.state_dict())
    for name, value in local.items():
        assert torch.equal(value, raw[f"base_model.model.model.mm_projector.{name}"])


def test_reference_contract_rejects_unmodelled_victim_tensor():
    model, reference = changed_model_and_reference()
    raw = raw_projector_state(model)
    raw["base_model.model.model.embed_tokens.weight"] = torch.randn(2, 3)
    with pytest.raises(ValueError, match="unsupported learned tensors"):
        audit_non_lora_reference_contract(raw, reference)


@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0])
def test_serialized_non_lora_matches_materialized_projector(alpha):
    model, reference = changed_model_and_reference()
    raw = raw_projector_state(model)
    serialized = repaired_non_lora_state(raw, reference, alpha)
    apply_projector_interpolation(model, reference, alpha)
    expected = raw_projector_state(model)
    assert serialized.keys() == expected.keys()
    for key in expected:
        assert torch.equal(serialized[key], expected[key])


def test_materialized_non_lora_preserves_runtime_dtype_and_values():
    model, reference = changed_model_and_reference()
    model.multi_modal_projector.half()
    reference.half()
    raw = {
        key: value.to(torch.bfloat16)
        for key, value in raw_projector_state(model).items()
    }
    model.multi_modal_projector.load_state_dict(
        {key.split("mm_projector.", 1)[1]: value for key, value in raw.items()}
    )
    apply_projector_interpolation(model, reference, 0.75)

    serialized = materialized_non_lora_state(raw, model.multi_modal_projector)
    expected = raw_projector_state(model)
    for key in expected:
        assert serialized[key].dtype == torch.float16
        assert torch.equal(serialized[key], expected[key])
