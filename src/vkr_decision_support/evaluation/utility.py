"""Deterministic attacker utility evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

from vkr_decision_support.bundles import AttackerActionBundleCandidate, DefenderActionBundleCandidate
from vkr_decision_support.domain import Actor, BeliefState
from vkr_decision_support.evaluation.errors import InvalidEvaluationBundleError
from vkr_decision_support.evaluation.model import (
    AttackerUtilityEstimate,
    EvaluationComponent,
    EvaluationConfig,
    UnsupportedComponent,
)
from vkr_decision_support.game import TransitionEvaluationResult
from vkr_decision_support.graph import IncidentGraph


_SUPPORTED_UTILITY_COMPONENTS = {
    "gained_access_value",
    "progress_to_goal",
    "attack_cost",
    "detection_risk",
    "blocked_penalty",
}


@dataclass(frozen=True, slots=True)
class _PrimitiveContext:
    candidate_id: str
    action_id: str
    target_id: str
    metadata: Mapping[str, Any]


def evaluate_attacker_utility(
    *,
    graph: IncidentGraph,
    belief: BeliefState,
    defender_bundle: DefenderActionBundleCandidate,
    attacker_bundle: AttackerActionBundleCandidate,
    transition_result: TransitionEvaluationResult,
    config: EvaluationConfig | None = None,
) -> AttackerUtilityEstimate:
    """Evaluate supported attacker utility components without mutating inputs."""

    if defender_bundle.actor is not Actor.DEFENDER:
        raise InvalidEvaluationBundleError("defender_bundle must have actor=defender.")
    if attacker_bundle.actor is not Actor.ATTACKER:
        raise InvalidEvaluationBundleError("attacker_bundle must have actor=attacker.")

    evaluation_config = config or EvaluationConfig()
    contexts = _bundle_contexts(attacker_bundle)
    components: list[EvaluationComponent] = []
    unsupported: list[UnsupportedComponent] = []

    requested = set(evaluation_config.requested_utility_components)
    if "gained_access_value" in requested:
        components.append(_gained_access_component(graph, transition_result))
    if "progress_to_goal" in requested:
        component = _progress_to_goal_component(graph, transition_result, evaluation_config)
        if component is None:
            unsupported.append(
                UnsupportedComponent(
                    evaluator="attacker_utility",
                    component="progress_to_goal",
                    reason="unsupported_component: no explicit target goal_value and no default_progress_to_goal configured",
                )
            )
        else:
            components.append(component)
    if "attack_cost" in requested:
        components.append(_attack_cost_component(attacker_bundle, contexts))
    if "detection_risk" in requested:
        components.append(_detection_risk_component(transition_result))
    if "blocked_penalty" in requested:
        components.append(_blocked_penalty_component(transition_result, evaluation_config))

    unsupported.extend(_unsupported_requested("attacker_utility", requested, _SUPPORTED_UTILITY_COMPONENTS))
    unsupported.extend(_transition_unsupported_components("attacker_utility", transition_result))

    return AttackerUtilityEstimate(
        defender_bundle_id=defender_bundle.bundle_id,
        attacker_bundle_id=attacker_bundle.bundle_id,
        total_utility=sum(component.weighted_value for component in components),
        components=tuple(components),
        unsupported_components=tuple(sorted(unsupported, key=_unsupported_sort_key)),
        notes=(
            "attacker utility evaluation is deterministic and side-effect free",
            "attacker utility is not the negative of defender loss",
        ),
    )


def _gained_access_component(
    graph: IncidentGraph,
    transition_result: TransitionEvaluationResult,
) -> EvaluationComponent:
    value = 0.0
    references: list[str] = []
    metadata: dict[str, float] = {}
    for change in transition_result.predicted_compromise_changes:
        node = graph.nodes.get(change.node_id)
        if node is None:
            continue
        contribution = node.business_value * change.delta_probability_estimate
        value += contribution
        references.append(change.node_id)
        metadata[change.node_id] = contribution

    return EvaluationComponent(
        name="gained_access_value",
        value=value,
        weighted_value=value,
        reason="gained access value uses transition compromise deltas and graph node business values",
        references=tuple(sorted(references)),
        metadata=metadata,
    )


def _progress_to_goal_component(
    graph: IncidentGraph,
    transition_result: TransitionEvaluationResult,
    config: EvaluationConfig,
) -> EvaluationComponent | None:
    value = 0.0
    references: list[str] = []
    metadata: dict[str, float] = {}
    for result in transition_result.attacker_action_results:
        node = graph.nodes.get(result.target_id)
        goal_value = config.default_progress_to_goal
        if node is not None:
            goal_value = _metadata_number(node.attributes, "goal_value", default=goal_value)
        if goal_value is None:
            continue
        contribution = goal_value * result.success_probability_estimate
        value += contribution
        references.append(result.target_id)
        metadata[result.candidate_id] = contribution

    if not metadata:
        return None

    return EvaluationComponent(
        name="progress_to_goal",
        value=value,
        weighted_value=value,
        reason="progress to goal uses explicit graph node goal_value and transition success estimates",
        references=tuple(sorted(references)),
        metadata=metadata,
    )


def _attack_cost_component(
    bundle: AttackerActionBundleCandidate,
    contexts: tuple[_PrimitiveContext, ...],
) -> EvaluationComponent:
    value = 0.0
    references: list[str] = []
    for context in contexts:
        cost = (
            _metadata_number(context.metadata, "attack_cost")
            + _metadata_number(context.metadata, "resource_cost")
            + _metadata_number(context.metadata, "operational_cost")
        )
        if cost == 0.0:
            cost = _metadata_number(context.metadata, "total_cost")
        if cost > 0.0:
            value += cost
            references.append(context.candidate_id)

    if value == 0.0 and bundle.total_cost > 0.0:
        value = bundle.total_cost
        references.append(bundle.bundle_id)

    return EvaluationComponent(
        name="attack_cost",
        value=value,
        weighted_value=-value,
        reason="attack cost subtracts explicit attacker primitive or bundle costs",
        references=tuple(references),
    )


def _detection_risk_component(transition_result: TransitionEvaluationResult) -> EvaluationComponent:
    value = transition_result.detection_probability_estimate
    return EvaluationComponent(
        name="detection_risk",
        value=value,
        weighted_value=-value,
        reason="detection risk subtracts the transition detection probability estimate",
    )


def _blocked_penalty_component(
    transition_result: TransitionEvaluationResult,
    config: EvaluationConfig,
) -> EvaluationComponent:
    value = len(transition_result.blocked_or_reduced_edges) * config.default_blocked_penalty
    return EvaluationComponent(
        name="blocked_penalty",
        value=value,
        weighted_value=-value,
        reason="blocked penalty subtracts configured penalty for explicitly blocked or reduced transition edges",
        references=transition_result.blocked_or_reduced_edges,
    )


def _bundle_contexts(bundle: AttackerActionBundleCandidate) -> tuple[_PrimitiveContext, ...]:
    candidate_metadata = bundle.metadata.get("candidate_metadata")
    if not isinstance(candidate_metadata, Mapping):
        candidate_metadata = {}

    contexts: list[_PrimitiveContext] = []
    for index, candidate_id in enumerate(bundle.candidate_ids):
        metadata = candidate_metadata.get(candidate_id, {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        contexts.append(
            _PrimitiveContext(
                candidate_id=candidate_id,
                action_id=bundle.action_ids[index],
                target_id=bundle.target_ids[index],
                metadata=dict(metadata),
            )
        )
    return tuple(contexts)


def _metadata_number(mapping: Mapping[str, Any], key: str, *, default: float | None = 0.0) -> float | None:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, Real):
        return default
    return float(value)


def _unsupported_requested(
    evaluator: str,
    requested: Iterable[str],
    supported: set[str],
) -> tuple[UnsupportedComponent, ...]:
    return tuple(
        UnsupportedComponent(
            evaluator=evaluator,
            component=component,
            reason=f"unsupported_component: '{component}' is not implemented by the deterministic evaluator",
        )
        for component in sorted(set(requested) - supported)
    )


def _transition_unsupported_components(
    evaluator: str,
    transition_result: TransitionEvaluationResult,
) -> tuple[UnsupportedComponent, ...]:
    return tuple(
        UnsupportedComponent(
            evaluator=evaluator,
            component="transition_effect",
            reason=f"unsupported_component: upstream transition effect was not interpreted: {effect.reason}",
            references=(effect.candidate_id, effect.action_id),
            metadata={"actor": effect.actor, "effect_type": effect.effect_type},
        )
        for effect in transition_result.unsupported_effects
    )


def _unsupported_sort_key(component: UnsupportedComponent) -> tuple[str, str, str]:
    return (component.evaluator, component.component, component.reason)
