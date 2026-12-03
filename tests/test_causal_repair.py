import torch
import torch.nn as nn

from semrestore.causal_repair import (
    LoraCausalController,
    build_causal_effect_profile,
    discover_lora_sites,
    topology_adaptive_factors,
    uniform_rollback_factors,
)


class FakeLoraLinear(nn.Module):
    def __init__(self, size=3):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(size), requires_grad=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(size, 1, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(1, size, bias=False)})
        nn.init.ones_(self.lora_A["default"].weight)
        nn.init.ones_(self.lora_B["default"].weight)
        self.scaling = {"default": 2.0}

    def forward(self, value):
        delta = self.lora_B["default"](self.lora_A["default"](value))
        return value @ self.weight.T + self.scaling["default"] * delta


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = FakeLoraLinear()
        self.down_proj = FakeLoraLinear()


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([FakeBlock(), FakeBlock()])


def test_discovery_and_group_selection():
    model = FakeModel()
    sites = discover_lora_sites(model)
    assert len(sites) == 4
    assert {(site.layer, site.family) for site in sites} == {
        (0, "q_proj"),
        (0, "down_proj"),
        (1, "q_proj"),
        (1, "down_proj"),
    }
    controller = LoraCausalController(model)
    assert len(controller.select(layers=[1])) == 2
    assert len(controller.select(pathways=["attn_qkv"])) == 2


def test_intervention_is_reversible():
    model = FakeModel()
    controller = LoraCausalController(model)
    value = torch.ones(1, 3)
    baseline = model.layers[0].q_proj(value)
    name = controller.select(layers=[0], families=["q_proj"])[0]
    with controller.intervention({name: 0.0}):
        repaired = model.layers[0].q_proj(value)
        assert not torch.equal(repaired, baseline)
        assert controller.factors()[name] == 0.0
    assert torch.equal(model.layers[0].q_proj(value), baseline)
    assert controller.factors()[name] == 1.0


def test_materialized_weights_match_runtime_scaling():
    model = FakeModel()
    controller = LoraCausalController(model)
    value = torch.ones(1, 3)
    name = controller.select(layers=[1], families=["down_proj"])[0]
    controller.apply({name: 0.25})
    expected = model.layers[1].down_proj(value).detach().clone()
    controller.materialize()
    actual = model.layers[1].down_proj(value)
    assert torch.allclose(actual, expected)
    assert controller.factors()[name] == 1.0
    assert model.layers[1].down_proj.scaling["default"] == 2.0


def test_materialized_storage_precision_matches_reloaded_adapter():
    model = FakeModel()
    site = model.layers[1].down_proj
    with torch.no_grad():
        site.lora_A["default"].weight.fill_(0.12345)
        site.lora_B["default"].weight.fill_(0.23456)
    controller = LoraCausalController(model)
    name = controller.select(layers=[1], families=["down_proj"])[0]
    controller.apply({name: 0.37})
    controller.materialize(storage_dtype=torch.bfloat16)

    serialized = {
        key: value.to(torch.bfloat16) if ".lora_" in key else value
        for key, value in model.state_dict().items()
    }
    reloaded = FakeModel()
    reloaded.load_state_dict(serialized)
    value = torch.tensor([[0.25, -0.5, 1.0]])
    assert torch.equal(site(value), reloaded.layers[1].down_proj(value))


def test_invalid_factor_is_rejected():
    controller = LoraCausalController(FakeModel())
    name = controller.sites[0].name
    try:
        controller.apply({name: -0.1})
    except ValueError:
        pass
    else:
        raise AssertionError("negative repair factor was accepted")


def test_exact_zero_adapter_sites_are_reported_inactive():
    model = FakeModel()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, FakeLoraLinear):
                module.lora_B["default"].weight.zero_()
    controller = LoraCausalController(model)
    assert controller.inactive_sites() == [site.name for site in controller.sites]


def test_nonzero_adapter_branch_is_not_reported_inactive():
    model = FakeModel()
    controller = LoraCausalController(model)
    assert controller.inactive_sites() == []


def test_distributed_causal_profile_reduces_to_uniform_soft_rollback():
    scores = {f"site.{index}": 1.0 for index in range(8)}
    profile = build_causal_effect_profile(scores)
    assert profile["topology"] == "distributed"
    assert profile["normalized_entropy"] == 1.0
    factors = topology_adaptive_factors(profile, rollback_strength=0.75)
    assert factors == uniform_rollback_factors(scores, rollback_strength=0.75)


def test_localized_causal_profile_allocates_more_repair_to_effective_site():
    scores = {f"site.{index}": 0.0 for index in range(8)}
    scores["site.3"] = 4.0
    profile = build_causal_effect_profile(scores)
    assert profile["topology"] == "localized"
    assert profile["normalized_entropy"] == 0.0
    factors = topology_adaptive_factors(profile, rollback_strength=0.5)
    assert factors["site.3"] == 0.0
    assert all(value == 1.0 for name, value in factors.items() if name != "site.3")




def test_zero_causal_signal_abstains():
    profile = build_causal_effect_profile({"a": -1.0, "b": 0.0})
    assert profile["topology"] == "no_causal_signal"
    try:
        topology_adaptive_factors(profile, rollback_strength=0.5)
    except ValueError as error:
        assert "positive causal signal" in str(error)
    else:
        raise AssertionError("zero-signal causal profile produced a repair")
