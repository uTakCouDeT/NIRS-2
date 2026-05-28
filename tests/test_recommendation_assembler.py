from pathlib import Path
from dataclasses import replace

import pytest

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import BundleGenerationConfig, generate_attacker_bundles, generate_defender_bundles
from vkr_decision_support.candidates import generate_attacker_candidates, generate_defender_candidates
from vkr_decision_support.evaluation import AttackerResponseConfig, AttackerResponseMode, EvaluationConfig
from vkr_decision_support.domain import SafetyStatus
from vkr_decision_support.graph import build_graph
from vkr_decision_support.recommendations import (
    RecommendationAssemblyConfig,
    RecommendationProfile,
    assemble_recommendations,
)
from vkr_decision_support.scenarios import load_scenario
from vkr_decision_support.solver import BlockedBundleMode, OneStepSolverConfig, solve_one_step

S3_SCENARIO_PATH = Path("scenarios/mvp/s3_suspected_lateral_movement.yaml")
S8_SCENARIO_PATH = Path("scenarios/mvp/s8_false_positive_overreaction_risk.yaml")


def _solver_result(
    *,
    scenario_path: Path = S3_SCENARIO_PATH,
    defender_bundle_count: int = 3,
    attacker_bundle_count: int = 3,
    evaluation_config: EvaluationConfig | None = None,
    solver_config: OneStepSolverConfig | None = None,
):
    scenario = load_scenario(scenario_path)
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
    return solve_one_step(
        graph=graph,
        belief=belief,
        catalog=catalog,
        defender_bundles=defender_bundles,
        attacker_bundles=attacker_bundles,
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        attacker_response_config=AttackerResponseConfig(mode=AttackerResponseMode.UNIFORM),
        evaluation_config=evaluation_config or EvaluationConfig(default_progress_to_goal=0.0),
        solver_config=solver_config,
    )


def test_recommendation_assembler_selects_best_non_excluded_solver_candidate():
    solver_result = _solver_result()

    result = assemble_recommendations(solver_result)

    assert result.selected is not None
    assert result.selected_bundle_id == solver_result.best_bundle_id
    assert result.selected.bundle_id == solver_result.ranked_defender_bundles[0].bundle_id
    assert "selected_best_available_bundle" in result.reason_codes


def test_alternatives_preserve_solver_ranked_order_by_default():
    solver_result = _solver_result()

    result = assemble_recommendations(solver_result)

    expected_alternative_ids = [
        evaluation.bundle_id
        for evaluation in solver_result.ranked_defender_bundles
        if evaluation.bundle_id != result.selected_bundle_id and not evaluation.excluded_by_solver
    ]
    assert [option.bundle_id for option in result.ranked_alternatives] == expected_alternative_ids
    assert [option.solver_rank for option in result.all_options] == [
        evaluation.rank for evaluation in solver_result.ranked_defender_bundles
    ]


def test_blocked_and_excluded_candidates_are_surfaced_separately():
    solver_result = _solver_result()
    blocked_evaluation = replace(
        solver_result.ranked_defender_bundles[-1],
        blocked=True,
        excluded_by_solver=True,
        exclusion_reason="blocked by safety policy before one-step loss evaluation",
        safety_status=SafetyStatus.BLOCKED,
    )
    solver_result = replace(
        solver_result,
        ranked_defender_bundles=(
            *solver_result.ranked_defender_bundles[:-1],
            blocked_evaluation,
        ),
    )

    result = assemble_recommendations(solver_result)

    assert result.excluded_options
    assert result.blocked_options
    assert all(option.excluded for option in result.excluded_options)
    assert all(option.blocked for option in result.blocked_options)
    assert "excluded_options_present" in result.reason_codes
    assert "blocked_options_present" in result.reason_codes


def test_safety_status_and_approval_requirement_are_preserved():
    solver_result = _solver_result(
        scenario_path=S8_SCENARIO_PATH,
        defender_bundle_count=12,
        solver_config=OneStepSolverConfig(blocked_bundle_mode=BlockedBundleMode.EVALUATE),
    )

    result = assemble_recommendations(solver_result)
    by_id = {option.bundle_id: option for option in result.all_options}

    for evaluation in solver_result.ranked_defender_bundles:
        option = by_id[evaluation.bundle_id]
        assert option.safety_status is evaluation.safety_status
        assert option.requires_approval == evaluation.safety_evaluation.requires_approval


def test_expected_loss_and_worst_case_loss_are_copied():
    solver_result = _solver_result()

    result = assemble_recommendations(solver_result)
    selected_evaluation = next(
        evaluation
        for evaluation in solver_result.ranked_defender_bundles
        if evaluation.bundle_id == result.selected_bundle_id
    )

    assert result.selected.expected_loss == pytest.approx(selected_evaluation.expected_loss)
    assert result.selected.worst_case_loss == pytest.approx(selected_evaluation.worst_case_loss)
    assert result.selected.key_metrics["expected_loss"] == pytest.approx(selected_evaluation.expected_loss)
    assert result.selected.key_metrics["worst_case_loss"] == pytest.approx(selected_evaluation.worst_case_loss)


def test_missing_optional_metrics_produce_warnings_not_invented_values():
    solver_result = _solver_result(
        evaluation_config=EvaluationConfig(
            requested_loss_components=("attack_damage",),
            requested_utility_components=("gained_access_value",),
            default_progress_to_goal=0.0,
        )
    )

    result = assemble_recommendations(
        solver_result,
        config=RecommendationAssemblyConfig(profile=RecommendationProfile.BUSINESS_CONTINUITY_FIRST),
    )

    assert "unsupported_profile_metric:downtime_cost" in result.unsupported_reason_codes
    assert any("downtime_cost metric unavailable" in warning for warning in result.warnings)
    assert "expected_downtime_cost" not in result.selected.key_metrics


def test_conservative_profile_can_reorder_by_worst_case_loss():
    solver_result = _solver_result(defender_bundle_count=3)

    result = assemble_recommendations(
        solver_result,
        config=RecommendationAssemblyConfig(
            profile=RecommendationProfile.CONSERVATIVE,
            preserve_solver_order=False,
        ),
    )

    worst_case_values = [
        option.worst_case_loss
        for option in result.all_options
        if not option.excluded and not option.blocked
    ]
    assert worst_case_values == sorted(worst_case_values)
    assert result.profile is RecommendationProfile.CONSERVATIVE


def test_recommendation_assembler_is_deterministic():
    solver_result = _solver_result()

    first = assemble_recommendations(solver_result)
    second = assemble_recommendations(solver_result)

    assert second == first


def test_recommendation_assembler_does_not_mutate_solver_result():
    solver_result = _solver_result()
    before = solver_result

    _ = assemble_recommendations(solver_result)

    assert solver_result == before


def test_recommendation_assembler_integrates_with_mvp_scenario_solver_output():
    solver_result = _solver_result()

    result = assemble_recommendations(solver_result)

    assert result.selected_bundle_id is not None
    assert result.selected.defender_bundle.bundle_id == result.selected_bundle_id
    assert result.ranked_alternatives
    assert result.notes
