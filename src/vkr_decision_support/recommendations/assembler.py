"""Recommendation assembly from one-step solver output."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from math import inf

from vkr_decision_support.domain import SafetyStatus
from vkr_decision_support.recommendations.model import (
    RecommendationAssemblyConfig,
    RecommendationAssemblyResult,
    RecommendationOption,
    RecommendationProfile,
)
from vkr_decision_support.solver import DefenderBundleEvaluation, OneStepSolverResult


def assemble_recommendations(
    solver_result: OneStepSolverResult,
    config: RecommendationAssemblyConfig | None = None,
) -> RecommendationAssemblyResult:
    """Build structured MVP recommendations from a one-step solver result."""

    assembly_config = config or RecommendationAssemblyConfig()
    ranked_evaluations, profile_warnings, unsupported_reason_codes = _rank_for_profile(
        solver_result.ranked_defender_bundles,
        assembly_config,
    )
    selected_evaluation = _selected_evaluation(ranked_evaluations)
    selected_expected_loss = (
        selected_evaluation.expected_loss
        if selected_evaluation is not None
        else None
    )
    options = tuple(
        _option_from_evaluation(
            evaluation,
            rank=index + 1,
            selected_expected_loss=selected_expected_loss,
        )
        for index, evaluation in enumerate(ranked_evaluations)
    )
    selected = next((option for option in options if _is_selectable(option)), None)
    selected_bundle_id = selected.bundle_id if selected is not None else None
    blocked_options = tuple(option for option in options if option.blocked)
    excluded_options = tuple(option for option in options if option.excluded)
    ranked_alternatives = tuple(
        option
        for option in options
        if option is not selected and not option.excluded
    )
    warnings = tuple(dict.fromkeys((*solver_result.warnings, *profile_warnings, *_option_warnings(options))))
    reason_codes = _result_reason_codes(selected, options, assembly_config.profile)

    return RecommendationAssemblyResult(
        selected=selected,
        selected_bundle_id=selected_bundle_id,
        ranked_alternatives=ranked_alternatives,
        blocked_options=blocked_options,
        excluded_options=excluded_options,
        all_options=options,
        profile=assembly_config.profile,
        reason_codes=reason_codes,
        warnings=warnings,
        unsupported_reason_codes=tuple(dict.fromkeys(unsupported_reason_codes)),
    )


def _rank_for_profile(
    evaluations: tuple[DefenderBundleEvaluation, ...],
    config: RecommendationAssemblyConfig,
) -> tuple[tuple[DefenderBundleEvaluation, ...], tuple[str, ...], tuple[str, ...]]:
    if config.preserve_solver_order and config.profile is RecommendationProfile.BALANCED:
        return evaluations, (), ()

    if config.profile is RecommendationProfile.BALANCED:
        return evaluations, (), ()

    warnings: list[str] = []
    unsupported: list[str] = []
    if config.profile is RecommendationProfile.CONSERVATIVE:
        return tuple(sorted(evaluations, key=_conservative_key)), (), ()

    if config.profile is RecommendationProfile.BUSINESS_CONTINUITY_FIRST:
        if not _has_metric(evaluations, "downtime_cost"):
            warnings.append("business_continuity_first profile requires downtime_cost metrics; solver order preserved")
            unsupported.append("unsupported_profile_metric:downtime_cost")
            return evaluations, tuple(warnings), tuple(unsupported)
        return tuple(sorted(evaluations, key=lambda item: _metric_profile_key(item, "downtime_cost"))), (), ()

    if config.profile is RecommendationProfile.FORENSICS_FIRST:
        if not _has_metric(evaluations, "evidence_loss"):
            warnings.append("forensics_first profile requires evidence_loss metrics; solver order preserved")
            unsupported.append("unsupported_profile_metric:evidence_loss")
            return evaluations, tuple(warnings), tuple(unsupported)
        return tuple(sorted(evaluations, key=lambda item: _metric_profile_key(item, "evidence_loss"))), (), ()

    return evaluations, (), ()


def _option_from_evaluation(
    evaluation: DefenderBundleEvaluation,
    *,
    rank: int,
    selected_expected_loss: float | None,
) -> RecommendationOption:
    metrics = _key_metrics(evaluation)
    regret, regret_reason = _regret(evaluation, selected_expected_loss)
    reason_codes = _reason_codes(evaluation, regret_reason=regret_reason)
    warnings = tuple(dict.fromkeys((*evaluation.warnings, *_metric_warnings(evaluation))))

    return RecommendationOption(
        bundle_id=evaluation.bundle_id,
        rank=rank,
        solver_rank=evaluation.rank,
        defender_bundle=evaluation.defender_bundle,
        expected_loss=evaluation.expected_loss,
        worst_case_loss=evaluation.worst_case_loss,
        regret=regret,
        regret_unavailable_reason=regret_reason,
        safety_status=evaluation.safety_status,
        requires_approval=evaluation.safety_status is SafetyStatus.REQUIRES_APPROVAL,
        blocked=evaluation.blocked,
        excluded=evaluation.excluded_by_solver,
        exclusion_reason=evaluation.exclusion_reason,
        key_metrics=metrics,
        reason_codes=reason_codes,
        warnings=warnings,
    )


def _selected_evaluation(
    evaluations: tuple[DefenderBundleEvaluation, ...],
) -> DefenderBundleEvaluation | None:
    for evaluation in evaluations:
        if evaluation.excluded_by_solver or evaluation.blocked:
            continue
        return evaluation
    return None


def _is_selectable(option: RecommendationOption) -> bool:
    return not option.excluded and not option.blocked


def _key_metrics(evaluation: DefenderBundleEvaluation) -> dict[str, float]:
    metrics = {}
    for key, value in (
        ("expected_loss", evaluation.expected_loss),
        ("worst_case_loss", evaluation.worst_case_loss),
        ("best_case_loss", evaluation.best_case_loss),
        ("attacker_success_proxy", evaluation.attacker_success_proxy),
        ("expected_response_cost", evaluation.expected_response_cost),
        ("expected_downtime_cost", _expected_component_value(evaluation, "downtime_cost")),
        ("expected_evidence_loss", _expected_component_value(evaluation, "evidence_loss")),
    ):
        if value is not None:
            metrics[key] = value
    return metrics


def _expected_component_value(
    evaluation: DefenderBundleEvaluation,
    component_name: str,
) -> float | None:
    if not evaluation.per_attacker_outcomes:
        return None
    values = [
        outcome.response_probability * outcome.defender_loss.component_values.get(component_name, 0.0)
        for outcome in evaluation.per_attacker_outcomes
    ]
    if not any(value != 0.0 for value in values):
        return None
    return sum(values)


def _regret(
    evaluation: DefenderBundleEvaluation,
    selected_expected_loss: float | None,
) -> tuple[float | None, str | None]:
    if evaluation.expected_loss is None:
        return None, "regret_unavailable:expected_loss_missing"
    if selected_expected_loss is None:
        return None, "regret_unavailable:selected_expected_loss_missing"
    return max(0.0, evaluation.expected_loss - selected_expected_loss), None


def _reason_codes(
    evaluation: DefenderBundleEvaluation,
    *,
    regret_reason: str | None,
) -> tuple[str, ...]:
    codes = ["solver_rank_preserved", f"safety:{evaluation.safety_status.value}"]
    if evaluation.excluded_by_solver:
        codes.append("excluded_by_solver")
    if evaluation.blocked:
        codes.append("blocked_by_safety")
    if evaluation.safety_status is SafetyStatus.REQUIRES_APPROVAL:
        codes.append("approval_required")
    if evaluation.expected_loss is not None:
        codes.append("expected_loss_available")
    if evaluation.worst_case_loss is not None:
        codes.append("worst_case_loss_available")
    if regret_reason is None:
        codes.append("regret_available")
    else:
        codes.append(regret_reason)
    if evaluation.unsupported_components:
        codes.append("unsupported_components_present")
    return tuple(dict.fromkeys(codes))


def _metric_warnings(evaluation: DefenderBundleEvaluation) -> tuple[str, ...]:
    warnings: list[str] = []
    if evaluation.expected_loss is None:
        warnings.append(f"expected_loss unavailable for defender bundle '{evaluation.bundle_id}'")
    if evaluation.worst_case_loss is None:
        warnings.append(f"worst_case_loss unavailable for defender bundle '{evaluation.bundle_id}'")
    if _expected_component_value(evaluation, "downtime_cost") is None:
        warnings.append(f"downtime_cost metric unavailable for defender bundle '{evaluation.bundle_id}'")
    if _expected_component_value(evaluation, "evidence_loss") is None:
        warnings.append(f"evidence_loss metric unavailable for defender bundle '{evaluation.bundle_id}'")
    return tuple(warnings)


def _option_warnings(options: Iterable[RecommendationOption]) -> tuple[str, ...]:
    return tuple(warning for option in options for warning in option.warnings)


def _result_reason_codes(
    selected: RecommendationOption | None,
    options: tuple[RecommendationOption, ...],
    profile: RecommendationProfile,
) -> tuple[str, ...]:
    codes = [f"profile:{profile.value}"]
    if selected is None:
        codes.append("no_selectable_bundle")
    else:
        codes.append("selected_best_available_bundle")
    if any(option.excluded for option in options):
        codes.append("excluded_options_present")
    if any(option.blocked for option in options):
        codes.append("blocked_options_present")
    return tuple(codes)


def _conservative_key(evaluation: DefenderBundleEvaluation) -> tuple[int, int, float, float, str]:
    return (
        int(evaluation.excluded_by_solver),
        int(evaluation.blocked),
        _sortable(evaluation.worst_case_loss),
        _sortable(evaluation.expected_loss),
        evaluation.bundle_id,
    )


def _metric_profile_key(
    evaluation: DefenderBundleEvaluation,
    component_name: str,
) -> tuple[int, int, float, float, str]:
    return (
        int(evaluation.excluded_by_solver),
        int(evaluation.blocked),
        _sortable(_expected_component_value(evaluation, component_name)),
        _sortable(evaluation.expected_loss),
        evaluation.bundle_id,
    )


def _has_metric(
    evaluations: tuple[DefenderBundleEvaluation, ...],
    component_name: str,
) -> bool:
    return any(_expected_component_value(evaluation, component_name) is not None for evaluation in evaluations)


def _sortable(value: float | None) -> float:
    return inf if value is None else value
