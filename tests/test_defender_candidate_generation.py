from pathlib import Path

import pytest

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.candidates import (
    CandidateApplicabilityStatus,
    DefenderCandidateGenerationConfig,
    generate_defender_candidates,
)
from vkr_decision_support.domain import (
    AccessLevelDistribution,
    Actor,
    BeliefState,
    DefenderAction,
    NodeType,
    Scenario,
)
from vkr_decision_support.graph import build_graph
from vkr_decision_support.scenarios import load_scenario

MVP_SCENARIO_DIR = Path("scenarios/mvp")
MVP_SCENARIO_PATHS = [
    MVP_SCENARIO_DIR / "s2_anomalous_login_after_phishing.yaml",
    MVP_SCENARIO_DIR / "s3_suspected_lateral_movement.yaml",
    MVP_SCENARIO_DIR / "s5_confirmed_ioc_on_host.yaml",
    MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml",
]


def _candidate_context(scenario_path: Path):
    scenario = load_scenario(scenario_path)
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    return scenario, graph, belief, catalog


def _scenario_with_defender_actions(
    actions: list[DefenderAction],
    *,
    access_belief: dict[str, AccessLevelDistribution] | None = None,
) -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_defender_candidate_generation",
            "title": "Test defender candidate generation",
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
            "initial_belief": BeliefState(
                time_step=0,
                access_belief=access_belief or {},
            ).model_dump(mode="python"),
            "action_catalogs": {
                "defender": [action.model_dump(mode="python") for action in actions],
                "attacker": [],
            },
        }
    )


def test_generates_defender_candidates_for_each_mvp_scenario():
    for scenario_path in MVP_SCENARIO_PATHS:
        scenario, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_defender_candidates(graph, belief, catalog)

        assert candidates, scenario.id
        defender_ids = {action.id for action in catalog.defender_actions()}
        assert {candidate.action_id for candidate in candidates}.issubset(defender_ids)


def test_no_attacker_actions_are_returned_for_mvp_scenarios():
    for scenario_path in MVP_SCENARIO_PATHS:
        _, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_defender_candidates(graph, belief, catalog)

        assert all(catalog.get(candidate.action_id).actor is Actor.DEFENDER for candidate in candidates)


def test_candidates_target_only_graph_nodes():
    for scenario_path in MVP_SCENARIO_PATHS:
        _, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_defender_candidates(graph, belief, catalog)

        assert all(candidate.target_id in graph.nodes for candidate in candidates)
        assert all(graph.get_node(candidate.target_id).type is candidate.target_type for candidate in candidates)


def test_candidate_target_type_matches_configured_action_target_type():
    for scenario_path in MVP_SCENARIO_PATHS:
        _, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_defender_candidates(graph, belief, catalog)

        assert all(catalog.get(candidate.action_id).target_type is candidate.target_type for candidate in candidates)


def test_belief_threshold_marks_low_compromise_non_investigative_action_not_applicable():
    contain = DefenderAction(
        id="def-isolate-host",
        target_type=NodeType.HOST,
        parameters={"category": "containment"},
    )
    monitor = DefenderAction(
        id="def-increase-monitoring",
        target_type=NodeType.HOST,
        parameters={"category": "monitoring"},
    )
    scenario = _scenario_with_defender_actions(
        [contain, monitor],
        access_belief={
            "host-ws-17": AccessLevelDistribution(
                no_access=0.9,
                user=0.08,
                privileged=0.02,
                persistent=0.0,
            )
        },
    )
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)

    candidates = generate_defender_candidates(
        graph,
        belief,
        catalog,
        config=DefenderCandidateGenerationConfig(min_compromise_probability=0.5),
    )

    by_action_id = {candidate.action_id: candidate for candidate in candidates}
    assert by_action_id["def-isolate-host"].applicability_status is CandidateApplicabilityStatus.NOT_APPLICABLE
    assert by_action_id["def-increase-monitoring"].applicability_status is CandidateApplicabilityStatus.APPLICABLE


def test_ioc_related_candidate_appears_in_confirmed_ioc_mvp_scenario():
    _, graph, belief, catalog = _candidate_context(MVP_SCENARIO_DIR / "s5_confirmed_ioc_on_host.yaml")

    candidates = generate_defender_candidates(graph, belief, catalog)

    ioc_candidates = [candidate for candidate in candidates if candidate.target_type is NodeType.IOC]
    assert ioc_candidates
    assert all(candidate.target_id in graph.nodes for candidate in ioc_candidates)


def test_false_positive_scenario_avoids_broad_low_evidence_non_investigative_candidates():
    _, graph, belief, catalog = _candidate_context(MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml")
    config = DefenderCandidateGenerationConfig(min_compromise_probability=0.9)

    candidates = generate_defender_candidates(graph, belief, catalog, config=config)

    finance_candidates = [
        candidate
        for candidate in candidates
        if candidate.target_id == "host-finance-01"
        and not _is_belief_optional_category(candidate.metadata.get("action_category"), config)
        and candidate.metadata.get("belief_probability_kind") == "compromise_probability"
    ]

    assert finance_candidates
    assert all(
        candidate.applicability_status is not CandidateApplicabilityStatus.APPLICABLE
        for candidate in finance_candidates
    )


def test_unsupported_preconditions_are_skipped_safely():
    action = DefenderAction(
        id="def-isolate-host",
        target_type=NodeType.HOST,
        preconditions=[{"type": "not_already_isolated"}],
    )
    scenario = _scenario_with_defender_actions(
        [action],
        access_belief={
            "host-ws-17": AccessLevelDistribution(
                no_access=0.1,
                user=0.8,
                privileged=0.1,
                persistent=0.0,
            )
        },
    )
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)

    candidates = generate_defender_candidates(graph, belief, catalog)

    assert len(candidates) == 1
    assert candidates[0].applicability_status is CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION
    assert "unsupported precondition skipped" in candidates[0].reasons


def test_candidate_generation_does_not_mutate_graph_belief_or_catalog():
    _, graph, belief, catalog = _candidate_context(MVP_SCENARIO_DIR / "s2_anomalous_login_after_phishing.yaml")
    graph_snapshot = (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, tuple(edge_ids)) for node_id, edge_ids in graph.outgoing_edge_ids.items()),
        tuple((node_id, tuple(edge_ids)) for node_id, edge_ids in graph.incoming_edge_ids.items()),
    )
    belief_snapshot = belief.model_dump(mode="python")
    catalog_snapshot = (
        catalog.action_ids,
        tuple(action.model_dump(mode="python") for action in catalog.defender_actions()),
        tuple(action.model_dump(mode="python") for action in catalog.attacker_actions()),
    )

    _ = generate_defender_candidates(graph, belief, catalog)

    assert graph_snapshot == (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, tuple(edge_ids)) for node_id, edge_ids in graph.outgoing_edge_ids.items()),
        tuple((node_id, tuple(edge_ids)) for node_id, edge_ids in graph.incoming_edge_ids.items()),
    )
    assert belief.model_dump(mode="python") == belief_snapshot
    assert catalog_snapshot == (
        catalog.action_ids,
        tuple(action.model_dump(mode="python") for action in catalog.defender_actions()),
        tuple(action.model_dump(mode="python") for action in catalog.attacker_actions()),
    )


def _is_belief_optional_category(category: object, config: DefenderCandidateGenerationConfig) -> bool:
    if not isinstance(category, str):
        return False
    normalized = category.casefold()
    return any(normalized == configured.casefold() for configured in config.belief_optional_categories)
