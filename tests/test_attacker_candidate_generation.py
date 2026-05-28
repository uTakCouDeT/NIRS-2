from pathlib import Path

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.candidates import (
    AttackerCandidateGenerationConfig,
    CandidateApplicabilityStatus,
    generate_attacker_candidates,
)
from vkr_decision_support.domain import (
    AccessLevelDistribution,
    Actor,
    AttackerAction,
    BeliefState,
    EdgeUsageBelief,
    IocBelief,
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


def _attacker_scenario(
    action: AttackerAction,
    *,
    belief: BeliefState,
    include_ioc: bool = False,
) -> Scenario:
    nodes = [
        {
            "id": "host-compromised",
            "type": "host",
            "criticality": "medium",
            "business_value": 0.4,
        },
        {
            "id": "host-target",
            "type": "host",
            "criticality": "high",
            "business_value": 0.8,
        },
        {
            "id": "host-unrelated",
            "type": "host",
            "criticality": "low",
            "business_value": 0.1,
        },
    ]
    edges = [
        {
            "id": "edge-compromised-target",
            "source": "host-compromised",
            "target": "host-target",
            "type": "host_communicates_with_host",
            "confidence": 0.9,
        }
    ]
    if include_ioc:
        nodes.append(
            {
                "id": "ioc-known-c2",
                "type": "ioc",
                "criticality": "high",
                "business_value": 0.1,
            }
        )
        edges.append(
            {
                "id": "edge-host-ioc",
                "source": "host-compromised",
                "target": "ioc-known-c2",
                "type": "host_connected_to_ioc",
                "confidence": 0.9,
            }
        )

    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_attacker_candidate_generation",
            "title": "Test attacker candidate generation",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {"nodes": nodes, "edges": edges},
            "initial_belief": belief.model_dump(mode="python"),
            "action_catalogs": {
                "defender": [],
                "attacker": [action.model_dump(mode="python")],
            },
        }
    )


def _movement_belief() -> BeliefState:
    return BeliefState(
        time_step=0,
        access_belief={
            "host-compromised": AccessLevelDistribution(
                no_access=0.1,
                user=0.8,
                privileged=0.1,
                persistent=0.0,
            ),
            "host-target": AccessLevelDistribution(
                no_access=0.95,
                user=0.05,
                privileged=0.0,
                persistent=0.0,
            ),
            "host-unrelated": AccessLevelDistribution(
                no_access=1.0,
                user=0.0,
                privileged=0.0,
                persistent=0.0,
            ),
        },
    )


def test_generates_attacker_candidates_for_each_mvp_scenario():
    for scenario_path in MVP_SCENARIO_PATHS:
        scenario, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_attacker_candidates(graph, belief, catalog)

        assert candidates, scenario.id
        attacker_ids = {action.id for action in catalog.attacker_actions()}
        assert {candidate.action_id for candidate in candidates}.issubset(attacker_ids)


def test_no_defender_actions_are_returned_for_mvp_scenarios():
    for scenario_path in MVP_SCENARIO_PATHS:
        _, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_attacker_candidates(graph, belief, catalog)

        assert all(catalog.get(candidate.action_id).actor is Actor.ATTACKER for candidate in candidates)


def test_attacker_candidates_respect_target_type_and_existing_graph_nodes():
    for scenario_path in MVP_SCENARIO_PATHS:
        _, graph, belief, catalog = _candidate_context(scenario_path)

        candidates = generate_attacker_candidates(graph, belief, catalog)

        assert all(candidate.target_id in graph.nodes for candidate in candidates)
        assert all(catalog.get(candidate.action_id).target_type is candidate.target_type for candidate in candidates)
        assert all(graph.get_node(candidate.target_id).type is candidate.target_type for candidate in candidates)


def test_thresholds_and_graph_structure_do_not_target_unrelated_hosts():
    action = AttackerAction(
        id="atk-move-laterally",
        target_type=NodeType.HOST,
        parameters={"edge_types": ["host_communicates_with_host"]},
    )
    scenario = _attacker_scenario(action, belief=_movement_belief())
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)

    candidates = generate_attacker_candidates(
        graph,
        belief,
        catalog,
        config=AttackerCandidateGenerationConfig(
            min_compromise_probability=0.5,
            min_source_compromise_probability=0.5,
        ),
    )

    assert any(
        candidate.target_id == "host-target"
        and candidate.metadata.get("source_node_id") == "host-compromised"
        and candidate.applicability_status is CandidateApplicabilityStatus.APPLICABLE
        for candidate in candidates
    )
    assert all(candidate.target_id != "host-unrelated" for candidate in candidates)


def test_s3_mvp_candidates_include_graph_edge_context_when_available():
    _, graph, belief, catalog = _candidate_context(MVP_SCENARIO_DIR / "s3_suspected_lateral_movement.yaml")

    candidates = generate_attacker_candidates(graph, belief, catalog)

    edge_context_candidates = [
        candidate
        for candidate in candidates
        if candidate.metadata.get("target_discovery") == "graph_edge"
        and candidate.metadata.get("edge_id") in graph.edges
    ]
    assert edge_context_candidates


def test_s5_mvp_generates_ioc_candidates_when_catalog_supports_ioc_targets():
    _, graph, belief, catalog = _candidate_context(MVP_SCENARIO_DIR / "s5_confirmed_ioc_on_host.yaml")
    ioc_action_ids = {action.id for action in catalog.attacker_actions() if action.target_type is NodeType.IOC}
    assert ioc_action_ids

    candidates = generate_attacker_candidates(graph, belief, catalog)

    ioc_candidates = [
        candidate
        for candidate in candidates
        if candidate.action_id in ioc_action_ids and candidate.target_type is NodeType.IOC
    ]
    assert ioc_candidates
    assert all(candidate.target_id in graph.nodes for candidate in ioc_candidates)


def test_false_positive_mvp_does_not_discover_low_belief_host_as_direct_compromise():
    _, _, belief, _ = _candidate_context(MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml")
    assert belief.access_belief["host-finance-01"].p_compromised < 0.2

    scenario, graph, belief, catalog = _candidate_context(MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml")
    candidates = generate_attacker_candidates(
        graph,
        belief,
        catalog,
        config=AttackerCandidateGenerationConfig(min_compromise_probability=0.9),
    )

    assert scenario.id == "S8_false_positive_overreaction_risk"
    assert all(
        not (
            candidate.target_id == "host-finance-01"
            and candidate.metadata.get("target_discovery") == "direct_belief"
        )
        for candidate in candidates
    )


def test_unsupported_attacker_preconditions_are_skipped_safely():
    action = AttackerAction(
        id="atk-move-laterally",
        target_type=NodeType.HOST,
        preconditions=[{"type": "requires_unmodeled_exploit"}],
    )
    scenario = _attacker_scenario(action, belief=_movement_belief())
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)

    candidates = generate_attacker_candidates(graph, belief, catalog)

    assert candidates
    assert all(
        candidate.applicability_status is CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION
        for candidate in candidates
    )
    assert all("unsupported precondition skipped" in candidate.reasons for candidate in candidates)


def test_ioc_and_edge_usage_belief_can_make_structural_candidate_relevant():
    action = AttackerAction(
        id="atk-connect-to-c2",
        target_type=NodeType.IOC,
        parameters={"edge_types": ["host_connected_to_ioc"]},
    )
    belief = BeliefState(
        time_step=0,
        access_belief={
            "host-compromised": AccessLevelDistribution(
                no_access=1.0,
                user=0.0,
                privileged=0.0,
                persistent=0.0,
            )
        },
        ioc_belief={"ioc-known-c2": IocBelief(malicious_probability=0.9)},
        edge_usage_belief={
            "edge-host-ioc": EdgeUsageBelief(used_by_attacker_probability=0.7),
        },
    )
    scenario = _attacker_scenario(action, belief=belief, include_ioc=True)
    graph = build_graph(scenario)
    catalog = build_action_catalog(scenario)

    candidates = generate_attacker_candidates(
        graph,
        belief,
        catalog,
        config=AttackerCandidateGenerationConfig(
            min_source_compromise_probability=0.9,
            min_edge_usage_probability=0.5,
        ),
    )

    assert any(
        candidate.target_id == "ioc-known-c2"
        and candidate.metadata.get("edge_id") == "edge-host-ioc"
        and candidate.applicability_status is CandidateApplicabilityStatus.APPLICABLE
        for candidate in candidates
    )
