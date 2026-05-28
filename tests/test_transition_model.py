from pathlib import Path

import pytest

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import (
    BundleGenerationConfig,
    generate_attacker_bundles,
    generate_defender_bundles,
)
from vkr_decision_support.candidates import (
    AttackerActionCandidate,
    CandidateApplicabilityStatus,
    DefenderActionCandidate,
    generate_attacker_candidates,
    generate_defender_candidates,
)
from vkr_decision_support.domain import (
    AccessLevelDistribution,
    ActionEffect,
    ActionEffectType,
    AttackerAction,
    BeliefState,
    DefenderAction,
    EdgeType,
    NodeType,
    Scenario,
)
from vkr_decision_support.game import TransitionEvaluationConfig, evaluate_transition
from vkr_decision_support.graph import build_graph
from vkr_decision_support.scenarios import load_scenario

S3_SCENARIO_PATH = Path("scenarios/mvp/s3_suspected_lateral_movement.yaml")


def _transition_scenario(
    *,
    defender_action: DefenderAction,
    attacker_action: AttackerAction,
) -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_transition_model",
            "title": "Test transition model",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {
                "nodes": [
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
                ],
                "edges": [
                    {
                        "id": "edge-compromised-target",
                        "source": "host-compromised",
                        "target": "host-target",
                        "type": EdgeType.HOST_COMMUNICATES_WITH_HOST.value,
                        "confidence": 0.9,
                        "parameters": {
                            "base_attack_success_probability": 0.4,
                            "base_detection_probability": 0.2,
                        },
                    }
                ],
            },
            "initial_belief": BeliefState(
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
                },
            ).model_dump(mode="python"),
            "action_catalogs": {
                "defender": [defender_action.model_dump(mode="python")],
                "attacker": [attacker_action.model_dump(mode="python")],
            },
        }
    )


def _defender_candidate(action_id: str = "def-restrict-network-access") -> DefenderActionCandidate:
    return DefenderActionCandidate(
        candidate_id=f"{action_id}:host-compromised",
        action_id=action_id,
        target_id="host-compromised",
        target_type=NodeType.HOST,
        applicability_status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=("test defender primitive",),
        metadata={"action_category": "containment"},
    )


def _attacker_candidate(action_id: str = "atk-move-laterally") -> AttackerActionCandidate:
    return AttackerActionCandidate(
        candidate_id=f"{action_id}:host-compromised:host-target:edge-compromised-target",
        action_id=action_id,
        target_id="host-target",
        target_type=NodeType.HOST,
        applicability_status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=("test attacker primitive",),
        metadata={
            "action_category": "movement",
            "source_node_id": "host-compromised",
            "edge_id": "edge-compromised-target",
            "edge_type": EdgeType.HOST_COMMUNICATES_WITH_HOST.value,
        },
    )


def _evaluation_context(
    *,
    defender_action: DefenderAction | None = None,
    attacker_action: AttackerAction | None = None,
):
    defender_action = defender_action or DefenderAction(
        id="def-restrict-network-access",
        target_type=NodeType.HOST,
        effects=[
            ActionEffect(
                type=ActionEffectType.TRANSITION_EFFECT,
                parameters={
                    "type": "reduce_attacker_success",
                    "multiplier": 0.5,
                    "applies_to_edge_types": [EdgeType.HOST_COMMUNICATES_WITH_HOST.value],
                },
            )
        ],
    )
    attacker_action = attacker_action or AttackerAction(
        id="atk-move-laterally",
        target_type=NodeType.HOST,
    )
    scenario = _transition_scenario(
        defender_action=defender_action,
        attacker_action=attacker_action,
    )
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    defender_candidate = _defender_candidate(defender_action.id)
    attacker_candidate = _attacker_candidate(attacker_action.id)
    defender_bundle = generate_defender_bundles([defender_candidate]).bundles[0]
    attacker_bundle = generate_attacker_bundles([attacker_candidate]).bundles[0]
    return graph, belief, catalog, defender_candidate, attacker_candidate, defender_bundle, attacker_bundle


def test_transition_evaluation_runs_for_mvp_scenario():
    scenario = load_scenario(S3_SCENARIO_PATH)
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    defender_candidates = generate_defender_candidates(graph, belief, catalog)
    attacker_candidates = generate_attacker_candidates(graph, belief, catalog)
    defender_bundle = generate_defender_bundles(
        defender_candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=1, max_bundles=1),
    ).bundles[0]
    attacker_bundle = generate_attacker_bundles(
        attacker_candidates,
        config=BundleGenerationConfig(max_attacker_bundle_size=1, max_bundles=1),
    ).bundles[0]

    result = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
    )

    assert result.defender_bundle_id == defender_bundle.bundle_id
    assert result.attacker_bundle_id == attacker_bundle.bundle_id
    assert result.attacker_action_results
    assert result.notes


def test_attacker_success_uses_edge_probability_belief_access_and_defender_modifier():
    graph, belief, catalog, defender_candidate, attacker_candidate, defender_bundle, attacker_bundle = (
        _evaluation_context()
    )

    result = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        defender_candidates=[defender_candidate],
        attacker_candidates=[attacker_candidate],
    )

    attacker_result = result.attacker_action_results[0]
    assert attacker_result.base_success_probability == pytest.approx(0.4)
    assert attacker_result.access_factor == pytest.approx(0.94)
    assert attacker_result.defender_success_multiplier == pytest.approx(0.5)
    assert attacker_result.success_probability_estimate == pytest.approx(0.188)
    assert attacker_result.detection_probability_estimate == pytest.approx(0.2)
    assert result.predicted_compromise_changes[0].delta_probability_estimate == pytest.approx(0.1786)


def test_defender_graph_effect_records_reduced_edge():
    defender_action = DefenderAction(
        id="def-restrict-network-access",
        target_type=NodeType.HOST,
        effects=[
            ActionEffect(
                type=ActionEffectType.GRAPH_EFFECT,
                parameters={
                    "type": "reduce_edge_reachability",
                    "edge_ids": ["edge-compromised-target"],
                    "multiplier": 0.25,
                },
            )
        ],
    )
    graph, belief, catalog, defender_candidate, attacker_candidate, defender_bundle, attacker_bundle = (
        _evaluation_context(defender_action=defender_action)
    )

    result = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        defender_candidates=[defender_candidate],
        attacker_candidates=[attacker_candidate],
    )

    assert result.blocked_or_reduced_edges == ("edge-compromised-target",)
    assert result.attacker_action_results[0].defender_success_multiplier == pytest.approx(0.25)


def test_unsupported_transition_effect_is_reported():
    defender_action = DefenderAction(
        id="def-custom-action",
        target_type=NodeType.HOST,
        effects=[
            ActionEffect(
                type=ActionEffectType.TRANSITION_EFFECT,
                parameters={"type": "unmodeled_custom_effect", "coefficient": 0.3},
            )
        ],
    )
    graph, belief, catalog, defender_candidate, attacker_candidate, defender_bundle, attacker_bundle = (
        _evaluation_context(defender_action=defender_action)
    )

    result = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        defender_candidates=[defender_candidate],
        attacker_candidates=[attacker_candidate],
    )

    assert len(result.unsupported_effects) == 1
    assert result.unsupported_effects[0].reason.startswith("unsupported transition effect")


def test_transition_evaluation_is_deterministic():
    graph, belief, catalog, defender_candidate, attacker_candidate, defender_bundle, attacker_bundle = (
        _evaluation_context()
    )
    kwargs = {
        "graph": graph,
        "belief": belief,
        "catalog": catalog,
        "defender_bundle": defender_bundle,
        "attacker_bundle": attacker_bundle,
        "defender_candidates": [defender_candidate],
        "attacker_candidates": [attacker_candidate],
    }

    first = evaluate_transition(**kwargs)
    second = evaluate_transition(**kwargs)

    assert second == first


def test_transition_evaluation_does_not_mutate_graph_or_belief():
    graph, belief, catalog, defender_candidate, attacker_candidate, defender_bundle, attacker_bundle = (
        _evaluation_context()
    )
    graph_snapshot = (
        graph.node_ids,
        graph.edge_ids,
        tuple((edge_id, edge.model_dump(mode="python")) for edge_id, edge in graph.edges.items()),
    )
    belief_snapshot = belief.model_dump(mode="python")

    _ = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        defender_candidates=[defender_candidate],
        attacker_candidates=[attacker_candidate],
    )

    assert graph_snapshot == (
        graph.node_ids,
        graph.edge_ids,
        tuple((edge_id, edge.model_dump(mode="python")) for edge_id, edge in graph.edges.items()),
    )
    assert belief.model_dump(mode="python") == belief_snapshot


def test_transition_evaluation_can_use_bundle_metadata_without_candidate_objects():
    graph, belief, catalog, _, _, defender_bundle, attacker_bundle = _evaluation_context()

    result = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        config=TransitionEvaluationConfig(default_success_probability=0.1),
    )

    assert result.defender_bundle_id == defender_bundle.bundle_id
    assert result.attacker_action_results[0].candidate_id in attacker_bundle.candidate_ids
