from dataclasses import replace
from pathlib import Path

import pytest

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import BundleGenerationConfig, generate_attacker_bundles, generate_defender_bundles
from vkr_decision_support.candidates import generate_attacker_candidates, generate_defender_candidates
from vkr_decision_support.domain import SafetyStatus
from vkr_decision_support.evaluation import AttackerResponseConfig, AttackerResponseMode, EvaluationConfig
from vkr_decision_support.explanation import build_explanation
from vkr_decision_support.graph import build_graph
from vkr_decision_support.recommendations import assemble_recommendations
from vkr_decision_support.scenarios import load_scenario
from vkr_decision_support.solver import solve_one_step

S3_SCENARIO_PATH = Path("scenarios/mvp/s3_suspected_lateral_movement.yaml")


def _context(
    *,
    defender_bundle_count: int = 3,
    attacker_bundle_count: int = 3,
    evaluation_config: EvaluationConfig | None = None,
):
    scenario = load_scenario(S3_SCENARIO_PATH)
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    defender_candidates = generate_defender_candidates(graph, belief, catalog)
    attacker_candidates = generate_attacker_candidates(graph, belief, catalog)
    defender_bundles = generate_defender_bundles(
        defender_candidates,
        config=BundleGenerationConfig(
            max_defender_bundle_size=1,
            max_bundles=defender_bundle_count,
        ),
    ).bundles
    attacker_bundles = generate_attacker_bundles(
        attacker_candidates,
        config=BundleGenerationConfig(
            max_attacker_bundle_size=1,
            max_bundles=attacker_bundle_count,
        ),
    ).bundles
    solver_result = solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=defender_bundles,
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        attacker_response_config=AttackerResponseConfig(mode=AttackerResponseMode.UNIFORM),
        evaluation_config=evaluation_config or EvaluationConfig(default_progress_to_goal=0.0),
    )
    recommendation = assemble_recommendations(solver_result)
    return graph, belief, solver_result, recommendation


def _selected_evaluation(solver_result, recommendation):
    return next(
        evaluation
        for evaluation in solver_result.ranked_defender_bundles
        if evaluation.bundle_id == recommendation.selected_bundle_id
    )


def test_explanation_for_selected_recommendation_lists_selected_actions():
    graph, belief, solver_result, recommendation = _context()

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert explanation.selected_bundle_id == recommendation.selected_bundle_id
    assert explanation.recommendation_status == "selected_bundle_available"
    assert explanation.selected_actions
    assert explanation.selected_actions[0].action_id
    assert explanation.selected_actions[0].target_id


def test_safety_reasons_are_propagated():
    graph, belief, solver_result, recommendation = _context()
    selected = _selected_evaluation(solver_result, recommendation)

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert explanation.safety_summary["status"] == selected.safety_status.value
    assert explanation.safety_summary["reasons"] == selected.safety_evaluation.reasons


def test_loss_metrics_are_copied_not_recomputed():
    graph, belief, solver_result, recommendation = _context()
    selected = _selected_evaluation(solver_result, recommendation)

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert explanation.loss_summary["expected_loss"] == pytest.approx(selected.expected_loss)
    assert explanation.loss_summary["worst_case_loss"] == pytest.approx(selected.worst_case_loss)
    assert explanation.loss_summary["metrics"]["expected_loss"] == pytest.approx(selected.expected_loss)


def test_attacker_response_summary_is_included():
    graph, belief, solver_result, recommendation = _context()
    selected = _selected_evaluation(solver_result, recommendation)

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert explanation.attacker_response_summary
    assert len(explanation.attacker_response_summary) == min(3, len(selected.per_attacker_outcomes))
    probabilities = [item["response_probability"] for item in explanation.attacker_response_summary]
    assert probabilities == sorted(probabilities, reverse=True)


def test_blocked_or_excluded_alternatives_can_be_surfaced():
    graph, belief, solver_result, recommendation = _context()
    blocked_option = replace(
        recommendation.ranked_alternatives[0],
        blocked=True,
        excluded=True,
        safety_status=SafetyStatus.BLOCKED,
        exclusion_reason="blocked by safety policy before one-step loss evaluation",
    )
    recommendation = replace(
        recommendation,
        ranked_alternatives=(blocked_option, *recommendation.ranked_alternatives[1:]),
        blocked_options=(blocked_option,),
        excluded_options=(blocked_option,),
    )

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert any(item["blocked"] for item in explanation.alternative_summary)
    assert any(item["excluded"] for item in explanation.alternative_summary)


def test_missing_optional_data_produces_warnings_not_crashes():
    _, _, _, recommendation = _context()

    explanation = build_explanation(recommendation=recommendation)

    assert explanation.selected_bundle_id == recommendation.selected_bundle_id
    assert explanation.attacker_response_summary == ()
    assert any("solver result was not provided" in warning for warning in explanation.warnings)
    assert any("belief was not provided" in warning for warning in explanation.warnings)


def test_belief_factors_are_included_when_belief_is_provided():
    graph, belief, solver_result, recommendation = _context()

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert explanation.belief_factors
    assert {"node_id", "compromise_probability", "most_likely_access_level"}.issubset(
        explanation.belief_factors[0]
    )


def test_explanation_builder_is_deterministic():
    graph, belief, solver_result, recommendation = _context()

    first = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )
    second = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert second == first


def test_explanation_builder_does_not_mutate_inputs():
    graph, belief, solver_result, recommendation = _context()
    graph_snapshot = (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
    )
    belief_snapshot = belief.model_dump(mode="python")
    solver_snapshot = solver_result
    recommendation_snapshot = recommendation

    _ = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert graph_snapshot == (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
    )
    assert belief.model_dump(mode="python") == belief_snapshot
    assert solver_result == solver_snapshot
    assert recommendation == recommendation_snapshot


def test_unsupported_items_are_propagated():
    graph, belief, solver_result, recommendation = _context(
        evaluation_config=EvaluationConfig(
            requested_loss_components=("attack_damage", "terminal_penalty"),
            requested_utility_components=("stealth_value",),
            default_progress_to_goal=0.0,
        )
    )

    explanation = build_explanation(
        recommendation=recommendation,
        solver_result=solver_result,
        graph=graph,
        belief=belief,
    )

    assert any("terminal_penalty" in item for item in explanation.unsupported_items)
    assert any("stealth_value" in item for item in explanation.unsupported_items)
