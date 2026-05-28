from pathlib import Path

import pytest

from vkr_decision_support.actions import (
    DuplicateActionIdError,
    UnknownActionError,
    actions_by_actor,
    actions_by_category,
    actions_by_target_type,
    build_action_catalog,
    compatible_with_node,
    compatible_with_target,
    get_action,
)
from vkr_decision_support.domain import (
    Actor,
    AttackerAction,
    DefenderAction,
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeType,
    Scenario,
)
from vkr_decision_support.scenarios import load_scenario

MVP_SCENARIO_DIR = Path("scenarios/mvp")
S2_SCENARIO_PATH = MVP_SCENARIO_DIR / "s2_anomalous_login_after_phishing.yaml"


def _mvp_scenario_paths() -> list[Path]:
    return sorted(MVP_SCENARIO_DIR.glob("*.yaml"))


def _scenario_with_actions(
    defender_actions: list[DefenderAction],
    attacker_actions: list[AttackerAction],
) -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_action_catalog",
            "title": "Test action catalog",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {
                "nodes": [
                    {
                        "id": "host-ws-17",
                        "type": "host",
                        "criticality": "medium",
                        "business_value": 0.35,
                    }
                ],
                "edges": [],
            },
            "action_catalogs": {
                "defender": [action.model_dump(mode="python") for action in defender_actions],
                "attacker": [action.model_dump(mode="python") for action in attacker_actions],
            },
        }
    )


def test_builds_catalog_from_s2_mvp_scenario():
    scenario = load_scenario(S2_SCENARIO_PATH)

    catalog = build_action_catalog(scenario)

    assert catalog.scenario_id == scenario.id
    assert catalog.action_count == len(scenario.action_catalogs.defender) + len(scenario.action_catalogs.attacker)
    assert catalog.defender_actions()
    assert catalog.attacker_actions()


def test_builds_catalogs_from_all_mvp_scenarios():
    for scenario_path in _mvp_scenario_paths():
        scenario = load_scenario(scenario_path)

        catalog = build_action_catalog(scenario)

        assert catalog.action_ids == tuple(
            action.id for action in [*scenario.action_catalogs.defender, *scenario.action_catalogs.attacker]
        )


def test_lists_actions_by_actor_and_preserves_original_objects():
    scenario = load_scenario(S2_SCENARIO_PATH)
    first_defender_action = scenario.action_catalogs.defender[0]
    first_attacker_action = scenario.action_catalogs.attacker[0]

    catalog = build_action_catalog(scenario)

    assert catalog.defender_actions()[0] is first_defender_action
    assert catalog.attacker_actions()[0] is first_attacker_action
    assert actions_by_actor(catalog, Actor.DEFENDER) == catalog.defender_actions()
    assert actions_by_actor(catalog, "attacker") == catalog.attacker_actions()


def test_lookup_by_id_and_missing_lookup_error():
    scenario = load_scenario(S2_SCENARIO_PATH)
    action = scenario.action_catalogs.defender[0]
    catalog = build_action_catalog(scenario)

    assert get_action(catalog, action.id) is action

    with pytest.raises(UnknownActionError, match="def-missing-action"):
        catalog.get("def-missing-action")


def test_filters_actions_by_target_type_and_node_compatibility():
    scenario = load_scenario(S2_SCENARIO_PATH)
    catalog = build_action_catalog(scenario)
    host_node = next(node for node in scenario.graph.nodes if node.type is NodeType.HOST)

    host_actions = actions_by_target_type(catalog, NodeType.HOST)

    assert host_actions
    assert host_actions == compatible_with_node(catalog, host_node)
    assert all(action.target_type is NodeType.HOST for action in host_actions)


def test_ioc_targets_are_supported_but_edge_targets_are_not_in_current_schema():
    scenario = load_scenario(MVP_SCENARIO_DIR / "s5_confirmed_ioc_on_host.yaml")
    catalog = build_action_catalog(scenario)
    ioc_node = next(node for node in scenario.graph.nodes if node.type is NodeType.IOC)
    edge = GraphEdge(
        id="edge-test",
        source="host-edr-01",
        target="ioc-known-c2",
        type=EdgeType.HOST_CONNECTED_TO_IOC,
        confidence=0.9,
    )

    assert compatible_with_target(catalog, ioc_node)
    assert compatible_with_target(catalog, edge) == ()


def test_filters_actions_by_category_when_parameter_is_present():
    collect = DefenderAction(
        id="def-collect-artifacts",
        target_type=NodeType.HOST,
        parameters={"category": "investigation"},
    )
    isolate = DefenderAction(
        id="def-isolate-host",
        target_type=NodeType.HOST,
        parameters={"category": "containment"},
    )
    scenario = _scenario_with_actions([collect, isolate], [])

    catalog = build_action_catalog(scenario)

    assert actions_by_category(catalog, "investigation") == (catalog.get("def-collect-artifacts"),)
    assert actions_by_category(catalog, "missing") == ()


def test_duplicate_action_ids_inside_defender_catalog_are_rejected():
    action = DefenderAction(id="def-collect-artifacts", target_type=NodeType.HOST)
    scenario = _scenario_with_actions([action, action], [])

    with pytest.raises(DuplicateActionIdError, match="def-collect-artifacts"):
        build_action_catalog(scenario)


def test_duplicate_action_ids_across_actors_are_rejected():
    defender = DefenderAction(id="shared-action-id", target_type=NodeType.HOST)
    attacker = AttackerAction(id="shared-action-id", target_type=NodeType.HOST)
    scenario = _scenario_with_actions([defender], [attacker])

    with pytest.raises(DuplicateActionIdError, match="shared-action-id"):
        build_action_catalog(scenario)


def test_scenario_action_objects_are_not_mutated():
    scenario = load_scenario(S2_SCENARIO_PATH)
    before = scenario.model_dump(mode="python")

    catalog = build_action_catalog(scenario)
    _ = catalog.by_target_type(NodeType.HOST)
    _ = catalog.by_actor(Actor.DEFENDER)
    _ = catalog.get(scenario.action_catalogs.defender[0].id)

    assert scenario.model_dump(mode="python") == before
