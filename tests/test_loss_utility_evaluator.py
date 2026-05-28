from pathlib import Path

import pytest

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import (
    AttackerActionBundleCandidate,
    BundleGenerationConfig,
    DefenderActionBundleCandidate,
    generate_attacker_bundles,
    generate_defender_bundles,
)
from vkr_decision_support.candidates import (
    generate_attacker_candidates,
    generate_defender_candidates,
)
from vkr_decision_support.domain import (
    AccessLevelDistribution,
    Actor,
    BeliefState,
    Criticality,
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeType,
)
from vkr_decision_support.evaluation import (
    EvaluationConfig,
    evaluate_attacker_utility,
    evaluate_defender_loss,
)
from vkr_decision_support.game import (
    AttackerActionTransitionResult,
    PredictedCompromiseChange,
    TransitionEvaluationResult,
    UnsupportedTransitionEffect,
    evaluate_transition,
)
from vkr_decision_support.graph import IncidentGraph, build_graph
from vkr_decision_support.scenarios import load_scenario

S3_SCENARIO_PATH = Path("scenarios/mvp/s3_suspected_lateral_movement.yaml")


def _graph() -> IncidentGraph:
    nodes = {
        "host-compromised": GraphNode(
            id="host-compromised",
            type=NodeType.HOST,
            criticality=Criticality.MEDIUM,
            business_value=0.4,
        ),
        "host-target": GraphNode(
            id="host-target",
            type=NodeType.HOST,
            criticality=Criticality.HIGH,
            business_value=0.8,
            attributes={"evidence_importance": 0.5, "goal_value": 0.6},
        ),
    }
    edges = {
        "edge-compromised-target": GraphEdge(
            id="edge-compromised-target",
            source="host-compromised",
            target="host-target",
            type=EdgeType.HOST_COMMUNICATES_WITH_HOST,
            confidence=0.9,
        )
    }
    return IncidentGraph(
        scenario_id="loss_utility_test",
        schema_version="1.0",
        scenario_title="Loss utility test",
        scenario_description=None,
        scenario_metadata={},
        nodes=nodes,
        edges=edges,
        outgoing_edge_ids={"host-compromised": ("edge-compromised-target",)},
        incoming_edge_ids={"host-target": ("edge-compromised-target",)},
    )


def _belief() -> BeliefState:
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
        },
        attacker_type_belief={"opportunistic": 0.7, "targeted": 0.3},
        attacker_goal_belief={"lateral_movement": 0.6, "data_access": 0.4},
    )


def _defender_bundle() -> DefenderActionBundleCandidate:
    return DefenderActionBundleCandidate(
        bundle_id="D:def-collect|def-isolate",
        actor=Actor.DEFENDER,
        candidate_ids=("def-collect:host-target", "def-isolate:host-target"),
        action_ids=("def-collect", "def-isolate"),
        target_ids=("host-target", "host-target"),
        size=2,
        total_cost=4.0,
        metadata={
            "candidate_metadata": {
                "def-collect:host-target": {
                    "resource_cost": 1.0,
                    "operational_cost": 0.2,
                    "downtime_cost": 0.1,
                    "evidence_loss_risk": 0.2,
                },
                "def-isolate:host-target": {
                    "resource_cost": 2.0,
                    "operational_cost": 0.3,
                    "downtime_cost": 0.4,
                    "evidence_loss_risk": 0.5,
                },
            }
        },
    )


def _attacker_bundle() -> AttackerActionBundleCandidate:
    return AttackerActionBundleCandidate(
        bundle_id="A:atk-move:host-target",
        actor=Actor.ATTACKER,
        candidate_ids=("atk-move:host-compromised:host-target",),
        action_ids=("atk-move",),
        target_ids=("host-target",),
        size=1,
        total_cost=0.5,
        metadata={
            "candidate_metadata": {
                "atk-move:host-compromised:host-target": {
                    "resource_cost": 0.3,
                    "operational_cost": 0.2,
                    "source_node_id": "host-compromised",
                    "edge_id": "edge-compromised-target",
                }
            }
        },
    )


def _transition_result(*, unsupported: bool = False) -> TransitionEvaluationResult:
    unsupported_effects = ()
    if unsupported:
        unsupported_effects = (
            UnsupportedTransitionEffect(
                actor=Actor.DEFENDER.value,
                candidate_id="def-custom:host-target",
                action_id="def-custom",
                effect_type="transition_effect",
                reason="unsupported transition effect at index 0: custom_effect",
                parameters={"type": "custom_effect"},
            ),
        )

    return TransitionEvaluationResult(
        defender_bundle_id=_defender_bundle().bundle_id,
        attacker_bundle_id=_attacker_bundle().bundle_id,
        attacker_action_results=(
            AttackerActionTransitionResult(
                candidate_id="atk-move:host-compromised:host-target",
                action_id="atk-move",
                target_id="host-target",
                source_node_id="host-compromised",
                edge_id="edge-compromised-target",
                base_success_probability=0.25,
                access_factor=1.0,
                defender_success_multiplier=1.0,
                success_probability_estimate=0.25,
                detection_probability_estimate=0.2,
            ),
        ),
        defender_effects=(),
        success_probability_estimate=0.25,
        detection_probability_estimate=0.2,
        predicted_compromise_changes=(
            PredictedCompromiseChange(
                node_id="host-target",
                current_compromise_probability=0.1,
                success_probability_estimate=0.25,
                delta_probability_estimate=0.225,
                reason="test transition delta",
            ),
        ),
        blocked_or_reduced_edges=("edge-compromised-target",),
        notes=("test transition result",),
        unsupported_effects=unsupported_effects,
    )


def _loss():
    return evaluate_defender_loss(
        graph=_graph(),
        belief=_belief(),
        defender_bundle=_defender_bundle(),
        attacker_bundle=_attacker_bundle(),
        transition_result=_transition_result(),
    )


def _utility():
    return evaluate_attacker_utility(
        graph=_graph(),
        belief=_belief(),
        defender_bundle=_defender_bundle(),
        attacker_bundle=_attacker_bundle(),
        transition_result=_transition_result(),
        config=EvaluationConfig(default_blocked_penalty=0.4),
    )


def test_defender_loss_result_structure_is_separate_from_utility_score():
    loss = _loss()

    assert loss.defender_bundle_id == _defender_bundle().bundle_id
    assert loss.attacker_bundle_id == _attacker_bundle().bundle_id
    assert loss.total_loss == pytest.approx(sum(component.weighted_value for component in loss.components))
    assert {component.name for component in loss.components} == {
        "attack_damage",
        "response_cost",
        "downtime_cost",
        "evidence_loss",
    }


def test_defender_loss_aggregates_response_downtime_and_evidence_costs():
    values = _loss().component_values

    assert values["response_cost"] == pytest.approx(3.5)
    assert values["downtime_cost"] == pytest.approx(0.5)
    assert values["evidence_loss"] == pytest.approx(0.35)


def test_defender_attack_damage_uses_transition_graph_and_belief():
    values = _loss().component_values

    assert values["attack_damage"] == pytest.approx(0.18)


def test_unsupported_loss_components_are_reported_explicitly():
    loss = evaluate_defender_loss(
        graph=_graph(),
        belief=_belief(),
        defender_bundle=_defender_bundle(),
        attacker_bundle=_attacker_bundle(),
        transition_result=_transition_result(unsupported=True),
        config=EvaluationConfig(
            requested_loss_components=("attack_damage", "terminal_penalty"),
        ),
    )

    assert [item.component for item in loss.unsupported_components] == [
        "terminal_penalty",
        "transition_effect",
    ]
    assert all("unsupported_component" in item.reason for item in loss.unsupported_components)


def test_attacker_utility_result_structure_is_not_negative_defender_loss():
    utility = _utility()
    loss = _loss()

    assert utility.total_utility != -loss.total_loss
    assert {component.name for component in utility.components} == {
        "gained_access_value",
        "progress_to_goal",
        "attack_cost",
        "detection_risk",
        "blocked_penalty",
    }


def test_attacker_utility_subtracts_attack_cost_detection_and_blocked_penalty():
    values = _utility().component_values

    assert values["attack_cost"] == pytest.approx(-0.5)
    assert values["detection_risk"] == pytest.approx(-0.2)
    assert values["blocked_penalty"] == pytest.approx(-0.4)


def test_attacker_utility_adds_gained_access_and_goal_progress():
    values = _utility().component_values

    assert values["gained_access_value"] == pytest.approx(0.18)
    assert values["progress_to_goal"] == pytest.approx(0.15)


def test_unsupported_utility_components_are_reported_explicitly():
    utility = evaluate_attacker_utility(
        graph=_graph(),
        belief=_belief(),
        defender_bundle=_defender_bundle(),
        attacker_bundle=_attacker_bundle(),
        transition_result=_transition_result(unsupported=True),
        config=EvaluationConfig(
            requested_utility_components=("persistence_value", "stealth_value"),
        ),
    )

    assert [item.component for item in utility.unsupported_components] == [
        "persistence_value",
        "stealth_value",
        "transition_effect",
    ]
    assert all("unsupported_component" in item.reason for item in utility.unsupported_components)


def test_loss_and_utility_evaluation_are_deterministic():
    kwargs = {
        "graph": _graph(),
        "belief": _belief(),
        "defender_bundle": _defender_bundle(),
        "attacker_bundle": _attacker_bundle(),
        "transition_result": _transition_result(),
    }

    assert evaluate_defender_loss(**kwargs) == evaluate_defender_loss(**kwargs)
    assert evaluate_attacker_utility(**kwargs) == evaluate_attacker_utility(**kwargs)


def test_loss_and_utility_do_not_mutate_inputs():
    graph = _graph()
    belief = _belief()
    defender_bundle = _defender_bundle()
    attacker_bundle = _attacker_bundle()
    transition_result = _transition_result()
    graph_snapshot = (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
    )
    belief_snapshot = belief.model_dump(mode="python")
    defender_metadata_snapshot = dict(defender_bundle.metadata)
    attacker_metadata_snapshot = dict(attacker_bundle.metadata)

    _ = evaluate_defender_loss(
        graph=graph,
        belief=belief,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        transition_result=transition_result,
    )
    _ = evaluate_attacker_utility(
        graph=graph,
        belief=belief,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        transition_result=transition_result,
    )

    assert graph_snapshot == (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
    )
    assert belief.model_dump(mode="python") == belief_snapshot
    assert defender_bundle.metadata == defender_metadata_snapshot
    assert attacker_bundle.metadata == attacker_metadata_snapshot


def test_loss_and_utility_run_after_transition_for_mvp_scenario():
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
    transition_result = evaluate_transition(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
    )

    loss = evaluate_defender_loss(
        graph=graph,
        belief=belief,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        transition_result=transition_result,
    )
    utility = evaluate_attacker_utility(
        graph=graph,
        belief=belief,
        defender_bundle=defender_bundle,
        attacker_bundle=attacker_bundle,
        transition_result=transition_result,
        config=EvaluationConfig(default_progress_to_goal=0.0),
    )

    assert loss.defender_bundle_id == transition_result.defender_bundle_id
    assert utility.attacker_bundle_id == transition_result.attacker_bundle_id
    assert loss.components
    assert utility.components
