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
    AttackerActionCandidate,
    CandidateApplicabilityStatus,
    DefenderActionCandidate,
    generate_attacker_candidates,
    generate_defender_candidates,
)
from vkr_decision_support.domain import (
    AccessLevelDistribution,
    ActionCosts,
    ActionEffect,
    ActionEffectType,
    Actor,
    AttackerAction,
    BeliefState,
    DefenderAction,
    EdgeType,
    NodeType,
    Scenario,
)
from vkr_decision_support.evaluation import (
    AttackerResponseConfig,
    AttackerResponseMode,
    EvaluationConfig,
)
from vkr_decision_support.graph import build_graph
from vkr_decision_support.scenarios import load_scenario
from vkr_decision_support.solver import BlockedBundleMode, OneStepSolverConfig, solve_one_step

S3_SCENARIO_PATH = Path("scenarios/mvp/s3_suspected_lateral_movement.yaml")


def _scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_one_step_solver",
            "title": "Test one-step solver",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {
                "nodes": [
                    {
                        "id": "host-source",
                        "type": "host",
                        "criticality": "medium",
                        "business_value": 0.4,
                    },
                    {
                        "id": "host-target",
                        "type": "host",
                        "criticality": "high",
                        "business_value": 1.0,
                        "attributes": {"goal_value": 0.5},
                    },
                ],
                "edges": [
                    {
                        "id": "edge-source-target",
                        "source": "host-source",
                        "target": "host-target",
                        "type": EdgeType.HOST_COMMUNICATES_WITH_HOST.value,
                        "confidence": 0.9,
                    }
                ],
            },
            "initial_belief": BeliefState(
                time_step=0,
                access_belief={
                    "host-source": AccessLevelDistribution(
                        no_access=0.0,
                        user=1.0,
                        privileged=0.0,
                        persistent=0.0,
                    ),
                    "host-target": AccessLevelDistribution(
                        no_access=1.0,
                        user=0.0,
                        privileged=0.0,
                        persistent=0.0,
                    ),
                },
            ).model_dump(mode="python"),
            "action_catalogs": {
                "defender": [
                    DefenderAction(
                        id="def-monitor",
                        target_type=NodeType.HOST,
                        costs=ActionCosts(resource_cost=0.1),
                    ).model_dump(mode="python"),
                    DefenderAction(
                        id="def-contain",
                        target_type=NodeType.HOST,
                        costs=ActionCosts(resource_cost=0.2),
                        effects=[
                            ActionEffect(
                                type=ActionEffectType.TRANSITION_EFFECT,
                                parameters={
                                    "type": "reduce_attacker_success",
                                    "multiplier": 0.25,
                                    "applies_to_categories": ["movement"],
                                },
                            )
                        ],
                    ).model_dump(mode="python"),
                    DefenderAction(
                        id="def-blocked",
                        target_type=NodeType.HOST,
                    ).model_dump(mode="python"),
                ],
                "attacker": [
                    AttackerAction(
                        id="atk-low",
                        target_type=NodeType.HOST,
                        parameters={"category": "movement", "success_probability": 0.2},
                    ).model_dump(mode="python"),
                    AttackerAction(
                        id="atk-high",
                        target_type=NodeType.HOST,
                        parameters={"category": "movement", "success_probability": 0.8},
                    ).model_dump(mode="python"),
                ],
            },
        }
    )


def _defender_candidate(action_id: str, *, blocked: bool = False) -> DefenderActionCandidate:
    metadata = {
        "resource_cost": 0.2 if action_id == "def-contain" else 0.1,
        "operational_cost": 0.0,
        "downtime_cost": 0.0,
        "evidence_loss_risk": 0.0,
    }
    if blocked:
        metadata["blocked"] = True
    return DefenderActionCandidate(
        candidate_id=f"{action_id}:host-source",
        action_id=action_id,
        target_id="host-source",
        target_type=NodeType.HOST,
        applicability_status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=("test defender primitive",),
        metadata=metadata,
    )


def _attacker_candidate(action_id: str) -> AttackerActionCandidate:
    return AttackerActionCandidate(
        candidate_id=f"{action_id}:host-source:host-target:edge-source-target",
        action_id=action_id,
        target_id="host-target",
        target_type=NodeType.HOST,
        applicability_status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=("test attacker primitive",),
        metadata={
            "action_category": "movement",
            "source_node_id": "host-source",
            "edge_id": "edge-source-target",
            "edge_type": EdgeType.HOST_COMMUNICATES_WITH_HOST.value,
            "total_cost": 0.0,
        },
    )


def _defender_bundle(candidate: DefenderActionCandidate) -> DefenderActionBundleCandidate:
    return DefenderActionBundleCandidate(
        bundle_id=f"D:{candidate.candidate_id}",
        actor=Actor.DEFENDER,
        candidate_ids=(candidate.candidate_id,),
        action_ids=(candidate.action_id,),
        target_ids=(candidate.target_id,),
        size=1,
        total_cost=float(candidate.metadata["resource_cost"]),
        metadata={"candidate_metadata": {candidate.candidate_id: candidate.metadata}},
    )


def _attacker_bundle(candidate: AttackerActionCandidate) -> AttackerActionBundleCandidate:
    return AttackerActionBundleCandidate(
        bundle_id=f"A:{candidate.candidate_id}",
        actor=Actor.ATTACKER,
        candidate_ids=(candidate.candidate_id,),
        action_ids=(candidate.action_id,),
        target_ids=(candidate.target_id,),
        size=1,
        total_cost=0.0,
        metadata={"candidate_metadata": {candidate.candidate_id: candidate.metadata}},
    )


def _context():
    scenario = _scenario()
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    defender_candidates = [
        _defender_candidate("def-monitor"),
        _defender_candidate("def-contain"),
        _defender_candidate("def-blocked", blocked=True),
    ]
    attacker_candidates = [_attacker_candidate("atk-low"), _attacker_candidate("atk-high")]
    defender_bundles = [_defender_bundle(candidate) for candidate in defender_candidates]
    attacker_bundles = [_attacker_bundle(candidate) for candidate in attacker_candidates]
    return graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles


def _by_bundle_id(result):
    return {evaluation.bundle_id: evaluation for evaluation in result.ranked_defender_bundles}


def test_solver_returns_ranked_defender_bundle_evaluations():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=defender_bundles[:2],
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        attacker_response_config=AttackerResponseConfig(mode=AttackerResponseMode.UNIFORM),
    )

    assert [evaluation.rank for evaluation in result.ranked_defender_bundles] == [1, 2]
    assert result.best_bundle_id == "D:def-contain:host-source"
    assert result.ranked_defender_bundles[0].expected_loss < result.ranked_defender_bundles[1].expected_loss


def test_attacker_response_probabilities_are_used_in_expected_loss():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=[defender_bundles[0]],
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        attacker_response_config=AttackerResponseConfig(mode=AttackerResponseMode.UNIFORM),
    )

    evaluation = result.ranked_defender_bundles[0]
    assert evaluation.attacker_response_probabilities == {
        "A:atk-high:host-source:host-target:edge-source-target": pytest.approx(0.5),
        "A:atk-low:host-source:host-target:edge-source-target": pytest.approx(0.5),
    }
    assert evaluation.expected_loss == pytest.approx(
        sum(
            outcome.response_probability * outcome.defender_loss_value
            for outcome in evaluation.per_attacker_outcomes
        )
    )


def test_worst_case_response_affects_expected_loss_field():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=[defender_bundles[0]],
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        attacker_response_config=AttackerResponseConfig(mode=AttackerResponseMode.WORST_CASE),
    )

    evaluation = result.ranked_defender_bundles[0]
    high_outcome = next(
        outcome
        for outcome in evaluation.per_attacker_outcomes
        if outcome.attacker_bundle_id.startswith("A:atk-high")
    )
    assert evaluation.attacker_response_result.selected_bundle_id == high_outcome.attacker_bundle_id
    assert high_outcome.response_probability == pytest.approx(1.0)
    assert evaluation.expected_loss == pytest.approx(high_outcome.defender_loss_value)


def test_blocked_defender_bundles_are_reported_and_excluded_by_default():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=[defender_bundles[0], defender_bundles[2]],
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
    )

    blocked = _by_bundle_id(result)["D:def-blocked:host-source"]
    assert blocked.blocked is True
    assert blocked.excluded_by_solver is True
    assert blocked.per_attacker_outcomes == ()
    assert result.best_bundle_id == "D:def-monitor:host-source"
    assert result.excluded_bundle_ids == ("D:def-blocked:host-source",)


def test_blocked_defender_bundles_can_be_evaluated_explicitly():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=[defender_bundles[2]],
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        solver_config=OneStepSolverConfig(blocked_bundle_mode=BlockedBundleMode.EVALUATE),
    )

    blocked = result.ranked_defender_bundles[0]
    assert blocked.blocked is True
    assert blocked.excluded_by_solver is False
    assert blocked.per_attacker_outcomes
    assert result.best_bundle_id is None


def test_unsupported_components_are_reported_from_loss_and_utility():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=[defender_bundles[0]],
        attacker_bundles=attacker_bundles[:1],
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        evaluation_config=EvaluationConfig(
            requested_loss_components=("attack_damage", "terminal_penalty"),
            requested_utility_components=("stealth_value",),
        ),
    )

    components = {component.component for component in result.unsupported_components}
    assert {"terminal_penalty", "stealth_value"}.issubset(components)
    assert result.ranked_defender_bundles[0].unsupported_components


def test_solver_result_is_deterministic_for_reordered_inputs():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()
    kwargs = {
        "graph": graph,
        "belief": belief,
        "catalog": catalog,
        "defender_candidates": defender_candidates,
        "attacker_candidates": attacker_candidates,
        "attacker_response_config": AttackerResponseConfig(mode=AttackerResponseMode.UNIFORM),
    }

    first = solve_one_step(
        defender_bundles=list(reversed(defender_bundles[:2])),
        attacker_bundles=list(reversed(attacker_bundles)),
        **kwargs,
    )
    second = solve_one_step(
        defender_bundles=defender_bundles[:2],
        attacker_bundles=attacker_bundles,
        **kwargs,
    )

    assert [item.bundle_id for item in first.ranked_defender_bundles] == [
        item.bundle_id for item in second.ranked_defender_bundles
    ]
    assert [item.expected_loss for item in first.ranked_defender_bundles] == [
        item.expected_loss for item in second.ranked_defender_bundles
    ]


def test_solver_does_not_mutate_graph_or_belief():
    graph, belief, catalog, defender_candidates, attacker_candidates, defender_bundles, attacker_bundles = _context()
    graph_snapshot = (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
        tuple((edge_id, edge.model_dump(mode="python")) for edge_id, edge in graph.edges.items()),
    )
    belief_snapshot = belief.model_dump(mode="python")

    _ = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=defender_bundles[:2],
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
    )

    assert graph_snapshot == (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
        tuple((edge_id, edge.model_dump(mode="python")) for edge_id, edge in graph.edges.items()),
    )
    assert belief.model_dump(mode="python") == belief_snapshot


def test_one_step_solver_runs_for_mvp_scenario():
    scenario = load_scenario(S3_SCENARIO_PATH)
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    defender_candidates = generate_defender_candidates(graph, belief, catalog)
    attacker_candidates = generate_attacker_candidates(graph, belief, catalog)
    defender_bundles = generate_defender_bundles(
        defender_candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=1, max_bundles=2),
    ).bundles
    attacker_bundles = generate_attacker_bundles(
        attacker_candidates,
        config=BundleGenerationConfig(max_attacker_bundle_size=1, max_bundles=3),
    ).bundles

    result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=defender_bundles,
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        evaluation_config=EvaluationConfig(default_progress_to_goal=0.0),
    )

    assert result.ranked_defender_bundles
    assert result.best_bundle_id in {evaluation.bundle_id for evaluation in result.ranked_defender_bundles}
    assert all(evaluation.safety_status for evaluation in result.ranked_defender_bundles)
