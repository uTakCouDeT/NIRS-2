"""Deterministic defender loss evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

from vkr_decision_support.bundles import AttackerActionBundleCandidate, DefenderActionBundleCandidate
from vkr_decision_support.domain import Actor, BeliefState
from vkr_decision_support.evaluation.errors import InvalidEvaluationBundleError
from vkr_decision_support.evaluation.model import (
    DefenderLossEstimate,
    EvaluationComponent,
    EvaluationConfig,
    UnsupportedComponent,
)
from vkr_decision_support.game import TransitionEvaluationResult
from vkr_decision_support.graph import IncidentGraph


_SUPPORTED_LOSS_COMPONENTS = {
    "attack_damage",
    "response_cost",
    "downtime_cost",
    "evidence_loss",
    "uncertainty_penalty",
}


@dataclass(frozen=True, slots=True)
class _PrimitiveContext:
    candidate_id: str
    action_id: str
    target_id: str
    metadata: Mapping[str, Any]


def evaluate_defender_loss(
    *,
    graph: IncidentGraph,
    belief: BeliefState,
    defender_bundle: DefenderActionBundleCandidate,
    attacker_bundle: AttackerActionBundleCandidate,
    transition_result: TransitionEvaluationResult,
    config: EvaluationConfig | None = None,
) -> DefenderLossEstimate:
    """Evaluate supported defender loss components without mutating inputs."""

    if defender_bundle.actor is not Actor.DEFENDER:
        raise InvalidEvaluationBundleError("defender_bundle must have actor=defender.")
    if attacker_bundle.actor is not Actor.ATTACKER:
        raise InvalidEvaluationBundleError("attacker_bundle must have actor=attacker.")

    evaluation_config = config or EvaluationConfig()
    contexts = _bundle_contexts(defender_bundle)
    components: list[EvaluationComponent] = []
    unsupported: list[UnsupportedComponent] = []

    requested = set(evaluation_config.requested_loss_components)
    if "attack_damage" in requested:
        components.append(_attack_damage_component(graph, belief, transition_result, evaluation_config))
    if "response_cost" in requested:
        components.append(_response_cost_component(defender_bundle, contexts))
    if "downtime_cost" in requested:
        components.append(_downtime_cost_component(contexts))
    if "evidence_loss" in requested:
        components.append(_evidence_loss_component(graph, contexts, evaluation_config))
    if "uncertainty_penalty" in requested:
        component = _uncertainty_penalty_component(belief, evaluation_config)
        if component is None:
            unsupported.append(
                UnsupportedComponent(
                    evaluator="defender_loss",
                    component="uncertainty_penalty",
                    reason="uncertainty penalty requires a positive uncertainty_penalty_weight and belief distributions",
                )
            )
        else:
            components.append(component)

    unsupported.extend(_unsupported_requested("defender_loss", requested, _SUPPORTED_LOSS_COMPONENTS))
    unsupported.extend(_transition_unsupported_components("defender_loss", transition_result))

    return DefenderLossEstimate(
        defender_bundle_id=defender_bundle.bundle_id,
        attacker_bundle_id=attacker_bundle.bundle_id,
        total_loss=sum(component.weighted_value for component in components),
        components=tuple(components),
        unsupported_components=tuple(sorted(unsupported, key=_unsupported_sort_key)),
        notes=(
            "defender loss evaluation is deterministic and side-effect free",
            "defender loss is not a solver score and does not apply safety policy",
        ),
    )


def _attack_damage_component(
    graph: IncidentGraph,
    belief: BeliefState,
    transition_result: TransitionEvaluationResult,
    config: EvaluationConfig,
) -> EvaluationComponent:
    value = 0.0
    references: list[str] = []
    metadata: dict[str, float] = {}
    for change in transition_result.predicted_compromise_changes:
        node = graph.nodes.get(change.node_id)
        if node is None:
            continue
        current_access = belief.access_belief.get(change.node_id)
        access_factor = 1.0
        if current_access is not None:
            access_factor = sum(
                current_access.probability_for(level) * factor
                for level, factor in config.access_damage_factors.items()
            )
        contribution = node.business_value * change.delta_probability_estimate * max(1.0, access_factor)
        value += contribution
        references.append(change.node_id)
        metadata[change.node_id] = contribution

    return EvaluationComponent(
        name="attack_damage",
        value=value,
        weighted_value=value,
        reason="attack damage uses transition compromise deltas and graph node business values",
        references=tuple(sorted(references)),
        metadata=metadata,
    )


def _response_cost_component(
    bundle: DefenderActionBundleCandidate,
    contexts: tuple[_PrimitiveContext, ...],
) -> EvaluationComponent:
    value = 0.0
    references: list[str] = []
    for context in contexts:
        cost = _metadata_number(context.metadata, "resource_cost") + _metadata_number(
            context.metadata,
            "operational_cost",
        )
        if cost > 0.0:
            value += cost
            references.append(context.candidate_id)

    if value == 0.0 and bundle.total_cost > 0.0:
        value = bundle.total_cost
        references.append(bundle.bundle_id)

    return EvaluationComponent(
        name="response_cost",
        value=value,
        weighted_value=value,
        reason="response cost uses explicit primitive resource/operational costs or bundle total cost fallback",
        references=tuple(references),
    )


def _downtime_cost_component(contexts: tuple[_PrimitiveContext, ...]) -> EvaluationComponent:
    value = sum(_metadata_number(context.metadata, "downtime_cost") for context in contexts)
    return EvaluationComponent(
        name="downtime_cost",
        value=value,
        weighted_value=value,
        reason="downtime cost uses explicit primitive candidate metadata",
        references=tuple(context.candidate_id for context in contexts),
    )


def _evidence_loss_component(
    graph: IncidentGraph,
    contexts: tuple[_PrimitiveContext, ...],
    config: EvaluationConfig,
) -> EvaluationComponent:
    value = 0.0
    metadata: dict[str, float] = {}
    for context in contexts:
        risk = _metadata_number(context.metadata, "evidence_loss_risk")
        node = graph.nodes.get(context.target_id)
        importance = config.default_evidence_importance
        if node is not None:
            importance = _metadata_number(node.attributes, "evidence_importance", default=importance)
        contribution = risk * importance
        value += contribution
        metadata[context.candidate_id] = contribution

    return EvaluationComponent(
        name="evidence_loss",
        value=value,
        weighted_value=value,
        reason="evidence loss uses explicit evidence loss risk and node evidence importance",
        references=tuple(context.target_id for context in contexts),
        metadata=metadata,
    )


def _uncertainty_penalty_component(
    belief: BeliefState,
    config: EvaluationConfig,
) -> EvaluationComponent | None:
    if config.uncertainty_penalty_weight <= 0.0:
        return None

    uncertainties: list[float] = []
    for distribution in (belief.attacker_type_belief, belief.attacker_goal_belief):
        if distribution:
            uncertainties.append(1.0 - max(distribution.values()))
    if not uncertainties:
        return None

    value = sum(uncertainties) / len(uncertainties)
    weighted = value * config.uncertainty_penalty_weight
    return EvaluationComponent(
        name="uncertainty_penalty",
        value=value,
        weighted_value=weighted,
        reason="uncertainty penalty uses configured weight and explicit belief distributions",
    )


def _bundle_contexts(bundle: DefenderActionBundleCandidate) -> tuple[_PrimitiveContext, ...]:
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


def _metadata_number(mapping: Mapping[str, Any], key: str, *, default: float = 0.0) -> float:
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
