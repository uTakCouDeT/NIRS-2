from pathlib import Path

from vkr_decision_support.domain import NodeType, ObservationType, Scenario
from vkr_decision_support.scenarios import load_scenario

MVP_SCENARIO_DIR = Path("scenarios/mvp")

EXPECTED_SCENARIO_IDS = {
    "S2_anomalous_login_after_phishing",
    "S3_suspected_lateral_movement",
    "S5_confirmed_ioc_on_host",
    "S8_false_positive_overreaction_risk",
}


def _mvp_scenario_paths() -> list[Path]:
    return sorted(MVP_SCENARIO_DIR.glob("*.yaml"))


def _load_mvp_scenarios() -> list[Scenario]:
    return [load_scenario(path) for path in _mvp_scenario_paths()]


def test_exact_mvp_scenario_files_are_present():
    scenario_ids = {load_scenario(path).id for path in _mvp_scenario_paths()}

    assert scenario_ids == EXPECTED_SCENARIO_IDS
    assert len(_mvp_scenario_paths()) == 4


def test_every_mvp_scenario_loads_as_scenario_object():
    for scenario in _load_mvp_scenarios():
        assert isinstance(scenario, Scenario)


def test_every_mvp_scenario_has_graph_nodes_edges_and_observations():
    for scenario in _load_mvp_scenarios():
        assert scenario.graph.nodes, scenario.id
        assert scenario.graph.edges, scenario.id
        assert scenario.initial_observations, scenario.id


def test_every_mvp_scenario_has_defender_and_attacker_actions():
    for scenario in _load_mvp_scenarios():
        assert scenario.action_catalogs.defender, scenario.id
        assert scenario.action_catalogs.attacker, scenario.id


def test_mvp_scenarios_cover_expected_core_shapes():
    scenarios = {scenario.id: scenario for scenario in _load_mvp_scenarios()}

    s2_node_types = {node.type for node in scenarios["S2_anomalous_login_after_phishing"].graph.nodes}
    assert {NodeType.ACCOUNT, NodeType.HOST, NodeType.SEGMENT}.issubset(s2_node_types)
    assert {
        ObservationType.PHISHING_REPORTED,
        ObservationType.ANOMALOUS_LOGIN,
    }.issubset({obs.type for obs in scenarios["S2_anomalous_login_after_phishing"].initial_observations})

    s3_node_types = [node.type for node in scenarios["S3_suspected_lateral_movement"].graph.nodes]
    assert s3_node_types.count(NodeType.HOST) >= 2
    assert NodeType.SERVICE in s3_node_types

    s5_node_types = {node.type for node in scenarios["S5_confirmed_ioc_on_host"].graph.nodes}
    assert {NodeType.HOST, NodeType.IOC}.issubset(s5_node_types)
    assert scenarios["S5_confirmed_ioc_on_host"].initial_belief is not None
    assert scenarios["S5_confirmed_ioc_on_host"].initial_belief.ioc_belief

    s8 = scenarios["S8_false_positive_overreaction_risk"]
    assert any(node.criticality.value == "critical" for node in s8.graph.nodes)
    assert s8.initial_belief is not None
    assert s8.initial_belief.access_belief["host-finance-01"].p_compromised < 0.2


def test_invalid_mvp_scenario_examples_are_not_introduced():
    all_files = sorted(path.name for path in MVP_SCENARIO_DIR.iterdir())

    assert all(name.endswith(".yaml") for name in all_files)
    assert sorted(path.name for path in _mvp_scenario_paths()) == all_files
