"""Structured explanation builder for one-step MVP recommendations."""

from __future__ import annotations

from collections.abc import Iterable

from vkr_decision_support.belief import MissingAccessBeliefError, compromised_probability, most_likely_access_level
from vkr_decision_support.domain import BeliefState, SafetyStatus
from vkr_decision_support.explanation.model import (
    OneStepRecommendationExplanation,
    SelectedActionExplanation,
)
from vkr_decision_support.graph import IncidentGraph
from vkr_decision_support.recommendations import RecommendationAssemblyResult, RecommendationOption
from vkr_decision_support.solver import DefenderBundleEvaluation, OneStepSolverResult


def build_explanation(
    *,
    recommendation: RecommendationAssemblyResult,
    solver_result: OneStepSolverResult | None = None,
    graph: IncidentGraph | None = None,
    belief: BeliefState | None = None,
    max_attacker_responses: int = 3,
    max_alternatives: int = 3,
) -> OneStepRecommendationExplanation:
    """Build a structured explanation without recomputing recommendation data."""

    selected_option = recommendation.selected
    selected_evaluation = _selected_evaluation(selected_option, solver_result)
    warnings = [
        *recommendation.warnings,
        *_missing_data_warnings(selected_option, selected_evaluation, solver_result),
    ]
    unsupported_items = [
        *recommendation.unsupported_reason_codes,
        *_solver_unsupported_items(solver_result),
        *_evaluation_unsupported_items(selected_evaluation),
    ]

    return OneStepRecommendationExplanation(
        selected_bundle_id=recommendation.selected_bundle_id,
        selected_actions=_selected_actions(selected_option),
        recommendation_status=_recommendation_status(selected_option),
        safety_summary=_safety_summary(selected_option, selected_evaluation),
        loss_summary=_loss_summary(selected_option, selected_evaluation),
        attacker_response_summary=_attacker_response_summary(
            selected_evaluation,
            max_items=max_attacker_responses,
        ),
        belief_factors=_belief_factors(selected_option, graph=graph, belief=belief, warnings=warnings),
        candidate_reasons=_candidate_reasons(selected_evaluation),
        alternative_summary=_alternative_summary(recommendation, max_items=max_alternatives),
        warnings=tuple(dict.fromkeys(warnings)),
        unsupported_items=tuple(dict.fromkeys(unsupported_items)),
    )


def _selected_evaluation(
    selected_option: RecommendationOption | None,
    solver_result: OneStepSolverResult | None,
) -> DefenderBundleEvaluation | None:
    if selected_option is None or solver_result is None:
        return None
    return next(
        (
            evaluation
            for evaluation in solver_result.ranked_defender_bundles
            if evaluation.bundle_id == selected_option.bundle_id
        ),
        None,
    )


def _selected_actions(
    selected_option: RecommendationOption | None,
) -> tuple[SelectedActionExplanation, ...]:
    if selected_option is None:
        return ()
    bundle = selected_option.defender_bundle
    candidate_metadata = bundle.metadata.get("candidate_metadata")
    if not isinstance(candidate_metadata, dict):
        candidate_metadata = {}
    actions = []
    for index, candidate_id in enumerate(bundle.candidate_ids):
        metadata = candidate_metadata.get(candidate_id, {})
        if not isinstance(metadata, dict):
            metadata = {}
        actions.append(
            SelectedActionExplanation(
                candidate_id=candidate_id,
                action_id=bundle.action_ids[index],
                target_id=bundle.target_ids[index],
                action_index=index,
                metadata=metadata,
            )
        )
    return tuple(actions)


def _recommendation_status(selected_option: RecommendationOption | None) -> str:
    if selected_option is None:
        return "no_selected_bundle"
    if selected_option.blocked:
        return "selected_bundle_blocked"
    if selected_option.excluded:
        return "selected_bundle_excluded"
    if selected_option.requires_approval:
        return "selected_bundle_requires_approval"
    return "selected_bundle_available"


def _safety_summary(
    selected_option: RecommendationOption | None,
    selected_evaluation: DefenderBundleEvaluation | None,
) -> dict[str, object]:
    if selected_option is None:
        return {
            "status": None,
            "requires_approval": False,
            "blocked": False,
            "reasons": (),
        }
    reasons = selected_evaluation.safety_evaluation.reasons if selected_evaluation is not None else ()
    return {
        "status": selected_option.safety_status.value,
        "requires_approval": selected_option.requires_approval,
        "blocked": selected_option.blocked,
        "excluded": selected_option.excluded,
        "reasons": tuple(reasons),
    }


def _loss_summary(
    selected_option: RecommendationOption | None,
    selected_evaluation: DefenderBundleEvaluation | None,
) -> dict[str, object]:
    if selected_option is None:
        return {
            "expected_loss": None,
            "worst_case_loss": None,
            "regret": None,
            "metrics": {},
            "component_values": {},
        }
    component_values: dict[str, float] = {}
    if selected_evaluation is not None:
        for outcome in selected_evaluation.per_attacker_outcomes:
            for name, value in outcome.defender_loss.component_values.items():
                component_values[name] = component_values.get(name, 0.0) + outcome.response_probability * value
    return {
        "expected_loss": selected_option.expected_loss,
        "worst_case_loss": selected_option.worst_case_loss,
        "regret": selected_option.regret,
        "regret_unavailable_reason": selected_option.regret_unavailable_reason,
        "metrics": dict(selected_option.key_metrics),
        "component_values": dict(sorted(component_values.items())),
    }


def _attacker_response_summary(
    selected_evaluation: DefenderBundleEvaluation | None,
    *,
    max_items: int,
) -> tuple[dict[str, object], ...]:
    if selected_evaluation is None:
        return ()
    outcomes = sorted(
        selected_evaluation.per_attacker_outcomes,
        key=lambda outcome: (-outcome.response_probability, outcome.attacker_bundle_id),
    )
    return tuple(
        {
            "attacker_bundle_id": outcome.attacker_bundle_id,
            "response_probability": outcome.response_probability,
            "attacker_utility": outcome.attacker_utility_value,
            "defender_loss": outcome.defender_loss_value,
            "attacker_success_proxy": outcome.attacker_success_proxy,
        }
        for outcome in outcomes[:max_items]
    )


def _belief_factors(
    selected_option: RecommendationOption | None,
    *,
    graph: IncidentGraph | None,
    belief: BeliefState | None,
    warnings: list[str],
) -> tuple[dict[str, object], ...]:
    if selected_option is None:
        return ()
    if belief is None:
        warnings.append("belief factors unavailable because belief was not provided")
        return ()

    factors = []
    for target_id in selected_option.defender_bundle.target_ids:
        try:
            factor: dict[str, object] = {
                "node_id": target_id,
                "compromise_probability": compromised_probability(belief, target_id),
                "most_likely_access_level": most_likely_access_level(belief, target_id).name,
            }
        except MissingAccessBeliefError:
            warnings.append(f"belief factors unavailable for node '{target_id}'")
            continue

        if graph is not None and target_id in graph.nodes:
            node = graph.nodes[target_id]
            factor["node_type"] = node.type.value
            factor["business_value"] = node.business_value
            factor["criticality"] = node.criticality.value
        factors.append(factor)

    return tuple(sorted(factors, key=lambda item: str(item["node_id"])))


def _candidate_reasons(
    selected_evaluation: DefenderBundleEvaluation | None,
) -> dict[str, tuple[str, ...]]:
    if selected_evaluation is None:
        return {}
    candidate_reasons = selected_evaluation.defender_bundle.metadata.get("candidate_reasons")
    if not isinstance(candidate_reasons, dict):
        candidate_reasons = {}
    result: dict[str, tuple[str, ...]] = {}
    for candidate_id in selected_evaluation.defender_bundle.candidate_ids:
        raw_reasons = candidate_reasons.get(candidate_id, ())
        if isinstance(raw_reasons, str):
            raw_reasons = (raw_reasons,)
        if isinstance(raw_reasons, Iterable):
            result[candidate_id] = tuple(str(reason) for reason in raw_reasons)
        else:
            result[candidate_id] = ()
    return result


def _alternative_summary(
    recommendation: RecommendationAssemblyResult,
    *,
    max_items: int,
) -> tuple[dict[str, object], ...]:
    options = (
        *recommendation.ranked_alternatives,
        *recommendation.excluded_options,
    )
    seen: set[str] = set()
    summary = []
    for option in options:
        if option.bundle_id in seen:
            continue
        seen.add(option.bundle_id)
        summary.append(
            {
                "bundle_id": option.bundle_id,
                "rank": option.rank,
                "solver_rank": option.solver_rank,
                "expected_loss": option.expected_loss,
                "worst_case_loss": option.worst_case_loss,
                "safety_status": option.safety_status.value,
                "requires_approval": option.requires_approval,
                "blocked": option.blocked,
                "excluded": option.excluded,
                "exclusion_reason": option.exclusion_reason,
                "reason_codes": option.reason_codes,
            }
        )
        if len(summary) >= max_items:
            break
    return tuple(summary)


def _missing_data_warnings(
    selected_option: RecommendationOption | None,
    selected_evaluation: DefenderBundleEvaluation | None,
    solver_result: OneStepSolverResult | None,
) -> tuple[str, ...]:
    warnings = []
    if selected_option is None:
        warnings.append("recommendation has no selected bundle")
    if selected_option is not None and solver_result is None:
        warnings.append("solver result was not provided; solver-backed explanation sections are limited")
    if selected_option is not None and solver_result is not None and selected_evaluation is None:
        warnings.append(f"selected bundle '{selected_option.bundle_id}' was not found in solver result")
    if selected_evaluation is None:
        warnings.append("attacker response summary unavailable because selected solver evaluation is missing")
        warnings.append("safety reasons unavailable because selected solver evaluation is missing")
    return tuple(warnings)


def _solver_unsupported_items(solver_result: OneStepSolverResult | None) -> tuple[str, ...]:
    if solver_result is None:
        return ()
    return tuple(
        f"{component.evaluator}:{component.component}:{component.reason}"
        for component in solver_result.unsupported_components
    )


def _evaluation_unsupported_items(
    selected_evaluation: DefenderBundleEvaluation | None,
) -> tuple[str, ...]:
    if selected_evaluation is None:
        return ()
    return tuple(
        f"{component.evaluator}:{component.component}:{component.reason}"
        for component in selected_evaluation.unsupported_components
    )
