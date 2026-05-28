"""Deterministic H=1 expected loss solver."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import inf

from vkr_decision_support.actions import ActionCatalog
from vkr_decision_support.bundles import AttackerActionBundleCandidate, DefenderActionBundleCandidate
from vkr_decision_support.candidates import AttackerActionCandidate, DefenderActionCandidate
from vkr_decision_support.domain import BeliefState, SafetyPolicy, SafetyStatus
from vkr_decision_support.evaluation import (
    AttackerResponseConfig,
    EvaluationConfig,
    UnsupportedComponent,
    evaluate_attacker_response,
    evaluate_attacker_utility,
    evaluate_defender_loss,
)
from vkr_decision_support.game import TransitionEvaluationConfig, evaluate_transition
from vkr_decision_support.graph import IncidentGraph
from vkr_decision_support.safety import SafetyEvaluationConfig, SafetyEvaluator
from vkr_decision_support.solver.model import (
    AttackerOutcomeEvaluation,
    BlockedBundleMode,
    DefenderBundleEvaluation,
    OneStepSolverConfig,
    OneStepSolverResult,
)


def solve_one_step(
    *,
    graph: IncidentGraph,
    belief: BeliefState,
    catalog: ActionCatalog,
    defender_bundles: Sequence[DefenderActionBundleCandidate],
    attacker_bundles: Sequence[AttackerActionBundleCandidate],
    defender_candidates: Sequence[DefenderActionCandidate] | Mapping[str, DefenderActionCandidate],
    attacker_candidates: Sequence[AttackerActionCandidate] | Mapping[str, AttackerActionCandidate] | None = None,
    safety_evaluator: SafetyEvaluator | None = None,
    safety_config: SafetyEvaluationConfig | None = None,
    safety_policy: SafetyPolicy | None = None,
    transition_config: TransitionEvaluationConfig | None = None,
    evaluation_config: EvaluationConfig | None = None,
    attacker_response_config: AttackerResponseConfig | None = None,
    solver_config: OneStepSolverConfig | None = None,
) -> OneStepSolverResult:
    """Evaluate prepared defender bundles against prepared attacker bundles.

    This function does not generate graph, belief, candidates, bundles,
    observations, or belief updates. It coordinates already implemented
    deterministic layers for the reduced H=1 MVP solver.
    """

    config = solver_config or OneStepSolverConfig()
    safety = safety_evaluator or SafetyEvaluator(config=safety_config, policy=safety_policy)
    sorted_defender_bundles = tuple(sorted(defender_bundles, key=lambda bundle: bundle.bundle_id))
    sorted_attacker_bundles = tuple(sorted(attacker_bundles, key=lambda bundle: bundle.bundle_id))

    evaluations = tuple(
        _evaluate_defender_bundle(
            graph=graph,
            belief=belief,
            catalog=catalog,
            defender_bundle=defender_bundle,
            attacker_bundles=sorted_attacker_bundles,
            defender_candidates=defender_candidates,
            attacker_candidates=attacker_candidates,
            safety_evaluator=safety,
            transition_config=transition_config,
            evaluation_config=evaluation_config,
            attacker_response_config=attacker_response_config,
            solver_config=config,
        )
        for defender_bundle in sorted_defender_bundles
    )
    ranked = _rank_defender_evaluations(evaluations, config)
    best_bundle_id = _best_bundle_id(ranked, config)

    unsupported_components = _deduplicate_unsupported(
        component
        for evaluation in ranked
        for component in evaluation.unsupported_components
    )
    warnings = tuple(
        dict.fromkeys(
            warning
            for evaluation in ranked
            for warning in evaluation.warnings
        )
    )

    return OneStepSolverResult(
        ranked_defender_bundles=ranked,
        best_bundle_id=best_bundle_id,
        warnings=warnings,
        unsupported_components=unsupported_components,
    )


def _evaluate_defender_bundle(
    *,
    graph: IncidentGraph,
    belief: BeliefState,
    catalog: ActionCatalog,
    defender_bundle: DefenderActionBundleCandidate,
    attacker_bundles: tuple[AttackerActionBundleCandidate, ...],
    defender_candidates: Sequence[DefenderActionCandidate] | Mapping[str, DefenderActionCandidate],
    attacker_candidates: Sequence[AttackerActionCandidate] | Mapping[str, AttackerActionCandidate] | None,
    safety_evaluator: SafetyEvaluator,
    transition_config: TransitionEvaluationConfig | None,
    evaluation_config: EvaluationConfig | None,
    attacker_response_config: AttackerResponseConfig | None,
    solver_config: OneStepSolverConfig,
) -> DefenderBundleEvaluation:
    safety_evaluation = safety_evaluator.evaluate_bundle(
        defender_bundle,
        candidates=defender_candidates,
        catalog=catalog,
        graph=graph,
    )
    blocked = safety_evaluation.status is SafetyStatus.BLOCKED
    if blocked and solver_config.blocked_bundle_mode is BlockedBundleMode.EXCLUDE:
        return _excluded_blocked_evaluation(defender_bundle, safety_evaluation)

    transition_results = []
    utility_estimates = []
    loss_estimates = []
    for attacker_bundle in attacker_bundles:
        transition_result = evaluate_transition(
            graph=graph,
            belief=belief,
            catalog=catalog,
            defender_bundle=defender_bundle,
            attacker_bundle=attacker_bundle,
            defender_candidates=defender_candidates,
            attacker_candidates=attacker_candidates,
            config=transition_config,
        )
        utility_estimate = evaluate_attacker_utility(
            graph=graph,
            belief=belief,
            defender_bundle=defender_bundle,
            attacker_bundle=attacker_bundle,
            transition_result=transition_result,
            config=evaluation_config,
        )
        loss_estimate = evaluate_defender_loss(
            graph=graph,
            belief=belief,
            defender_bundle=defender_bundle,
            attacker_bundle=attacker_bundle,
            transition_result=transition_result,
            config=evaluation_config,
        )
        transition_results.append(transition_result)
        utility_estimates.append(utility_estimate)
        loss_estimates.append(loss_estimate)

    attacker_response = evaluate_attacker_response(
        attacker_bundles=attacker_bundles,
        utility_estimates=utility_estimates,
        config=attacker_response_config,
    )
    probabilities = {response.bundle_id: response.probability for response in attacker_response.responses}
    response_by_bundle = {response.bundle_id: response for response in attacker_response.responses}

    outcomes = tuple(
        AttackerOutcomeEvaluation(
            attacker_bundle_id=attacker_bundle.bundle_id,
            attacker_bundle=attacker_bundle,
            transition_result=transition_result,
            attacker_utility=utility_estimate,
            defender_loss=loss_estimate,
            attacker_utility_value=utility_estimate.total_utility,
            defender_loss_value=loss_estimate.total_loss,
            response_probability=probabilities.get(attacker_bundle.bundle_id, 0.0),
            attacker_success_proxy=transition_result.success_probability_estimate,
            unsupported_components=_deduplicate_unsupported(
                (
                    *loss_estimate.unsupported_components,
                    *utility_estimate.unsupported_components,
                    *response_by_bundle.get(attacker_bundle.bundle_id, _EMPTY_RESPONSE).unsupported_components,
                )
            ),
        )
        for attacker_bundle, transition_result, utility_estimate, loss_estimate in zip(
            attacker_bundles,
            transition_results,
            utility_estimates,
            loss_estimates,
            strict=True,
        )
    )

    expected_loss = sum(outcome.response_probability * outcome.defender_loss_value for outcome in outcomes)
    worst_case_loss = max((outcome.defender_loss_value for outcome in outcomes), default=0.0)
    best_case_loss = min((outcome.defender_loss_value for outcome in outcomes), default=0.0)
    attacker_success_proxy = sum(
        outcome.response_probability * outcome.attacker_success_proxy
        for outcome in outcomes
    )
    expected_response_cost = _expected_component_value(outcomes, "response_cost")
    unsupported_components = _deduplicate_unsupported(
        component
        for outcome in outcomes
        for component in outcome.unsupported_components
    )
    warnings = [*attacker_response.warnings]
    if not attacker_bundles:
        warnings.append("no attacker bundles were provided; losses default to 0.0")
    if blocked:
        warnings.append("blocked defender bundle was evaluated because solver config explicitly requested it")

    return DefenderBundleEvaluation(
        rank=None,
        bundle_id=defender_bundle.bundle_id,
        defender_bundle=defender_bundle,
        safety_evaluation=safety_evaluation,
        safety_status=safety_evaluation.status,
        blocked=blocked,
        excluded_by_solver=False,
        exclusion_reason=None,
        per_attacker_outcomes=outcomes,
        attacker_response_probabilities={
            outcome.attacker_bundle_id: outcome.response_probability
            for outcome in outcomes
        },
        attacker_response_result=attacker_response,
        expected_loss=expected_loss,
        worst_case_loss=worst_case_loss,
        best_case_loss=best_case_loss,
        attacker_success_proxy=attacker_success_proxy,
        expected_response_cost=expected_response_cost,
        unsupported_components=unsupported_components,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _excluded_blocked_evaluation(
    defender_bundle: DefenderActionBundleCandidate,
    safety_evaluation,
) -> DefenderBundleEvaluation:
    return DefenderBundleEvaluation(
        rank=None,
        bundle_id=defender_bundle.bundle_id,
        defender_bundle=defender_bundle,
        safety_evaluation=safety_evaluation,
        safety_status=safety_evaluation.status,
        blocked=True,
        excluded_by_solver=True,
        exclusion_reason="blocked by safety policy before one-step loss evaluation",
        per_attacker_outcomes=(),
        attacker_response_probabilities={},
        attacker_response_result=None,
        expected_loss=None,
        worst_case_loss=None,
        best_case_loss=None,
        attacker_success_proxy=None,
        expected_response_cost=None,
        warnings=("blocked defender bundle excluded from one-step loss evaluation",),
    )


def _rank_defender_evaluations(
    evaluations: tuple[DefenderBundleEvaluation, ...],
    config: OneStepSolverConfig,
) -> tuple[DefenderBundleEvaluation, ...]:
    ranked = sorted(evaluations, key=lambda evaluation: _ranking_key(evaluation, config))
    return tuple(replace(evaluation, rank=index + 1) for index, evaluation in enumerate(ranked))


def _ranking_key(
    evaluation: DefenderBundleEvaluation,
    config: OneStepSolverConfig,
) -> tuple[int, int, float, float, float, str]:
    blocked_rank = 0 if config.rank_blocked_bundles else int(evaluation.blocked)
    return (
        int(evaluation.excluded_by_solver),
        blocked_rank,
        _sortable_loss(evaluation.expected_loss),
        _sortable_loss(evaluation.worst_case_loss),
        _sortable_loss(evaluation.expected_response_cost),
        evaluation.bundle_id,
    )


def _best_bundle_id(
    ranked: tuple[DefenderBundleEvaluation, ...],
    config: OneStepSolverConfig,
) -> str | None:
    for evaluation in ranked:
        if evaluation.excluded_by_solver:
            continue
        if evaluation.blocked and not config.rank_blocked_bundles:
            continue
        return evaluation.bundle_id
    return None


def _sortable_loss(value: float | None) -> float:
    return inf if value is None else value


def _expected_component_value(
    outcomes: tuple[AttackerOutcomeEvaluation, ...],
    component_name: str,
) -> float | None:
    if not outcomes:
        return None
    values = [
        outcome.response_probability * outcome.defender_loss.component_values.get(component_name, 0.0)
        for outcome in outcomes
    ]
    if not any(value != 0.0 for value in values):
        return None
    return sum(values)


def _deduplicate_unsupported(
    components,
) -> tuple[UnsupportedComponent, ...]:
    unique: dict[tuple[object, ...], UnsupportedComponent] = {}
    for component in components:
        unique[_unsupported_key(component)] = component
    return tuple(unique[key] for key in sorted(unique))


def _unsupported_key(component: UnsupportedComponent) -> tuple[object, ...]:
    return (
        component.evaluator,
        component.component,
        component.reason,
        component.references,
        tuple(sorted((str(key), repr(value)) for key, value in component.metadata.items())),
    )


class _EmptyResponse:
    unsupported_components: tuple[UnsupportedComponent, ...] = ()


_EMPTY_RESPONSE = _EmptyResponse()
