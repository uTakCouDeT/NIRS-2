"""Thin deterministic transition evaluator for action bundles."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from vkr_decision_support.actions import ActionCatalog
from vkr_decision_support.belief import MissingAccessBeliefError, compromised_probability
from vkr_decision_support.bundles import AttackerActionBundleCandidate, DefenderActionBundleCandidate
from vkr_decision_support.candidates import AttackerActionCandidate, DefenderActionCandidate
from vkr_decision_support.domain import Action, ActionEffectType, Actor, BeliefState, EdgeType, GraphEdge, NodeType
from vkr_decision_support.game.errors import InvalidTransitionBundleError, MissingTransitionCandidateError
from vkr_decision_support.game.model import (
    AttackerActionTransitionResult,
    DefenderTransitionEffect,
    PredictedCompromiseChange,
    TransitionEvaluationConfig,
    TransitionEvaluationResult,
    UnsupportedTransitionEffect,
    clamp_probability,
)
from vkr_decision_support.graph import IncidentGraph


_SUCCESS_PROBABILITY_KEYS = (
    "success_probability",
    "base_success_probability",
    "base_attack_success_probability",
)
_DETECTION_PROBABILITY_KEYS = (
    "detection_probability",
    "base_detection_probability",
)
_SUCCESS_MULTIPLIER_KEYS = (
    "success_probability_multiplier",
    "attack_success_multiplier",
    "transition_success_multiplier",
    "defender_success_multiplier",
)
_EDGE_MULTIPLIER_KEYS = (
    "edge_reachability_multiplier",
    "reachability_multiplier",
    "edge_success_multiplier",
)
_SUPPORTED_TRANSITION_EFFECT_TYPES = {
    "modify_attacker_success",
    "reduce_attacker_success",
    "reduce_lateral_movement_success",
    "reduce_success_probability",
}
_SUPPORTED_GRAPH_EFFECT_TYPES = {
    "block_edges",
    "disable_edges",
    "reduce_edge_reachability",
    "weaken_edges",
}


@dataclass(frozen=True, slots=True)
class _PrimitiveContext:
    candidate_id: str
    action_id: str
    target_id: str
    actor: Actor
    metadata: Mapping[str, Any]


def evaluate_transition(
    *,
    graph: IncidentGraph,
    belief: BeliefState,
    catalog: ActionCatalog,
    defender_bundle: DefenderActionBundleCandidate,
    attacker_bundle: AttackerActionBundleCandidate,
    defender_candidates: Sequence[DefenderActionCandidate] | Mapping[str, DefenderActionCandidate] | None = None,
    attacker_candidates: Sequence[AttackerActionCandidate] | Mapping[str, AttackerActionCandidate] | None = None,
    config: TransitionEvaluationConfig | None = None,
) -> TransitionEvaluationResult:
    """Evaluate one-step transition estimates without sampling or mutating inputs."""

    if defender_bundle.actor is not Actor.DEFENDER:
        raise InvalidTransitionBundleError("defender_bundle must have actor=defender.")
    if attacker_bundle.actor is not Actor.ATTACKER:
        raise InvalidTransitionBundleError("attacker_bundle must have actor=attacker.")

    transition_config = config or TransitionEvaluationConfig()
    defender_contexts = _bundle_contexts(defender_bundle, defender_candidates, Actor.DEFENDER)
    attacker_contexts = _bundle_contexts(attacker_bundle, attacker_candidates, Actor.ATTACKER)

    defender_effects, defender_unsupported = _evaluate_defender_effects(
        graph,
        catalog,
        defender_contexts,
    )
    attacker_results, attacker_unsupported = _evaluate_attacker_results(
        graph,
        belief,
        catalog,
        attacker_contexts,
        defender_effects,
        transition_config,
    )
    predicted_changes = _predicted_compromise_changes(belief, attacker_results)

    return TransitionEvaluationResult(
        defender_bundle_id=defender_bundle.bundle_id,
        attacker_bundle_id=attacker_bundle.bundle_id,
        attacker_action_results=attacker_results,
        defender_effects=defender_effects,
        success_probability_estimate=_aggregate_any_probability(
            result.success_probability_estimate for result in attacker_results
        ),
        detection_probability_estimate=_aggregate_any_probability(
            result.detection_probability_estimate for result in attacker_results
        ),
        predicted_compromise_changes=predicted_changes,
        blocked_or_reduced_edges=tuple(
            sorted(
                {
                    edge_id
                    for effect in defender_effects
                    for edge_id in effect.affected_edge_ids
                    if effect.success_multiplier is not None
                }
            )
        ),
        notes=(
            "transition evaluation is deterministic and does not sample outcomes",
            "transition evaluation does not mutate graph or belief",
            "transition evaluation does not update belief after transition",
        ),
        unsupported_effects=tuple(sorted((*defender_unsupported, *attacker_unsupported), key=_unsupported_sort_key)),
    )


def _evaluate_defender_effects(
    graph: IncidentGraph,
    catalog: ActionCatalog,
    contexts: tuple[_PrimitiveContext, ...],
) -> tuple[tuple[DefenderTransitionEffect, ...], tuple[UnsupportedTransitionEffect, ...]]:
    effects: list[DefenderTransitionEffect] = []
    unsupported: list[UnsupportedTransitionEffect] = []

    for context in contexts:
        action = catalog.get(context.action_id)
        effects.extend(_defender_parameter_effects(graph, context, action))
        for index, action_effect in enumerate(action.effects):
            parameters = action_effect.parameters
            declared_type = _effect_declared_type(parameters)
            if action_effect.type is ActionEffectType.TRANSITION_EFFECT:
                effect = _supported_transition_effect(graph, context, declared_type, parameters)
                if effect is None:
                    unsupported.append(
                        _unsupported_effect(
                            context,
                            action_effect.type.value,
                            f"unsupported transition effect at index {index}: {declared_type or 'missing type'}",
                            parameters,
                        )
                    )
                else:
                    effects.append(effect)
                continue

            if action_effect.type is ActionEffectType.GRAPH_EFFECT:
                effect = _supported_graph_effect(graph, context, declared_type, parameters)
                if effect is None:
                    unsupported.append(
                        _unsupported_effect(
                            context,
                            action_effect.type.value,
                            f"unsupported graph effect at index {index}: {declared_type or 'missing type'}",
                            parameters,
                        )
                    )
                else:
                    effects.append(effect)

    return tuple(sorted(effects, key=_defender_effect_sort_key)), tuple(unsupported)


def _evaluate_attacker_results(
    graph: IncidentGraph,
    belief: BeliefState,
    catalog: ActionCatalog,
    contexts: tuple[_PrimitiveContext, ...],
    defender_effects: tuple[DefenderTransitionEffect, ...],
    config: TransitionEvaluationConfig,
) -> tuple[tuple[AttackerActionTransitionResult, ...], tuple[UnsupportedTransitionEffect, ...]]:
    results: list[AttackerActionTransitionResult] = []
    unsupported: list[UnsupportedTransitionEffect] = []

    for context in contexts:
        action = catalog.get(context.action_id)
        edge = _context_edge(graph, context)
        base_success, base_success_reason = _base_success_probability(context, action, edge, config)
        detection, detection_reason = _detection_probability(context, action, edge, config)
        source_node_id = _metadata_string(context.metadata, "source_node_id")
        access_factor = _access_factor(belief, source_node_id or context.target_id, config)
        defender_multiplier, modifier_reasons = _defender_multiplier_for_context(context, defender_effects)
        success = clamp_probability(base_success * access_factor * defender_multiplier)

        for index, action_effect in enumerate(action.effects):
            if action_effect.type is ActionEffectType.TRANSITION_EFFECT:
                unsupported.append(
                    _unsupported_effect(
                        context,
                        action_effect.type.value,
                        f"attacker transition effect is not interpreted by the MVP evaluator at index {index}",
                        action_effect.parameters,
                    )
                )

        results.append(
            AttackerActionTransitionResult(
                candidate_id=context.candidate_id,
                action_id=context.action_id,
                target_id=context.target_id,
                source_node_id=source_node_id,
                edge_id=edge.id if edge is not None else _metadata_string(context.metadata, "edge_id"),
                base_success_probability=base_success,
                access_factor=access_factor,
                defender_success_multiplier=defender_multiplier,
                success_probability_estimate=success,
                detection_probability_estimate=detection,
                reasons=tuple(
                    reason
                    for reason in (
                        base_success_reason,
                        detection_reason,
                        f"access factor {access_factor:g} estimated from belief",
                        *modifier_reasons,
                    )
                    if reason
                ),
                metadata={
                    "action_name": action.name,
                    "action_category": _action_category(action, context),
                },
            )
        )

    return tuple(sorted(results, key=lambda item: item.candidate_id)), tuple(unsupported)


def _defender_parameter_effects(
    graph: IncidentGraph,
    context: _PrimitiveContext,
    action: Action,
) -> tuple[DefenderTransitionEffect, ...]:
    effects: list[DefenderTransitionEffect] = []
    multiplier = _first_number(action.parameters, _SUCCESS_MULTIPLIER_KEYS)
    if multiplier is not None:
        effects.append(
            DefenderTransitionEffect(
                candidate_id=context.candidate_id,
                action_id=context.action_id,
                target_id=context.target_id,
                effect_type="action_parameter_success_multiplier",
                success_multiplier=multiplier,
                reasons=(
                    f"action parameter declares attacker success multiplier {multiplier:g}",
                ),
                metadata=_applicability_metadata(action.parameters),
            )
        )

    edge_multiplier = _first_number(action.parameters, _EDGE_MULTIPLIER_KEYS)
    blocked_edges = _string_tuple(action.parameters.get("blocked_edge_ids"))
    reduced_edges = _string_tuple(action.parameters.get("reduced_edge_ids"))
    affected_edges = _affected_edges(graph, context, action.parameters)
    if blocked_edges:
        affected_edges = tuple(sorted({*affected_edges, *blocked_edges}))
    if reduced_edges:
        affected_edges = tuple(sorted({*affected_edges, *reduced_edges}))
    if affected_edges and edge_multiplier is not None:
        effects.append(
            DefenderTransitionEffect(
                candidate_id=context.candidate_id,
                action_id=context.action_id,
                target_id=context.target_id,
                effect_type="action_parameter_edge_multiplier",
                affected_edge_ids=affected_edges,
                success_multiplier=edge_multiplier,
                reasons=(
                    f"action parameter declares edge success multiplier {edge_multiplier:g}",
                ),
                metadata=_applicability_metadata(action.parameters),
            )
        )
    elif blocked_edges:
        effects.append(
            DefenderTransitionEffect(
                candidate_id=context.candidate_id,
                action_id=context.action_id,
                target_id=context.target_id,
                effect_type="action_parameter_block_edges",
                affected_edge_ids=tuple(sorted(blocked_edges)),
                success_multiplier=0.0,
                reasons=("action parameter declares blocked edges",),
                metadata=_applicability_metadata(action.parameters),
            )
        )

    return tuple(effects)


def _supported_transition_effect(
    graph: IncidentGraph,
    context: _PrimitiveContext,
    declared_type: str | None,
    parameters: Mapping[str, Any],
) -> DefenderTransitionEffect | None:
    if declared_type not in _SUPPORTED_TRANSITION_EFFECT_TYPES:
        return None

    multiplier = _first_number(parameters, ("multiplier", "success_multiplier", "attack_success_multiplier"))
    if multiplier is None:
        return None

    return DefenderTransitionEffect(
        candidate_id=context.candidate_id,
        action_id=context.action_id,
        target_id=context.target_id,
        effect_type=declared_type,
        affected_edge_ids=_affected_edges(graph, context, parameters),
        success_multiplier=multiplier,
        reasons=(f"transition effect declares attacker success multiplier {multiplier:g}",),
        metadata=_applicability_metadata(parameters),
    )


def _supported_graph_effect(
    graph: IncidentGraph,
    context: _PrimitiveContext,
    declared_type: str | None,
    parameters: Mapping[str, Any],
) -> DefenderTransitionEffect | None:
    if declared_type not in _SUPPORTED_GRAPH_EFFECT_TYPES:
        return None

    affected_edges = _affected_edges(graph, context, parameters)
    if not affected_edges:
        return None

    if declared_type in {"block_edges", "disable_edges"}:
        multiplier = 0.0
    else:
        multiplier = _first_number(parameters, ("multiplier", "reachability_multiplier", "edge_multiplier"))
        if multiplier is None:
            return None

    return DefenderTransitionEffect(
        candidate_id=context.candidate_id,
        action_id=context.action_id,
        target_id=context.target_id,
        effect_type=declared_type,
        affected_edge_ids=affected_edges,
        success_multiplier=multiplier,
        reasons=(f"graph effect '{declared_type}' applies edge multiplier {multiplier:g}",),
        metadata=_applicability_metadata(parameters),
    )


def _defender_multiplier_for_context(
    attacker_context: _PrimitiveContext,
    defender_effects: tuple[DefenderTransitionEffect, ...],
) -> tuple[float, tuple[str, ...]]:
    multiplier = 1.0
    reasons: list[str] = []
    for effect in defender_effects:
        if not _effect_applies_to_attacker(effect, attacker_context):
            continue
        if effect.success_multiplier is None:
            continue
        multiplier *= effect.success_multiplier
        reasons.append(
            f"defender effect '{effect.effect_type}' from '{effect.candidate_id}' applies multiplier {effect.success_multiplier:g}"
        )
    return multiplier, tuple(reasons)


def _effect_applies_to_attacker(effect: DefenderTransitionEffect, attacker_context: _PrimitiveContext) -> bool:
    metadata = effect.metadata
    action_ids = _string_tuple(metadata.get("applies_to_action_ids"))
    if action_ids and attacker_context.action_id not in action_ids:
        return False

    categories = _string_tuple(metadata.get("applies_to_categories"))
    attacker_category = _metadata_string(attacker_context.metadata, "action_category")
    if categories and attacker_category not in categories:
        return False

    target_ids = _string_tuple(metadata.get("applies_to_target_ids"))
    if target_ids and attacker_context.target_id not in target_ids:
        return False

    source_ids = _string_tuple(metadata.get("applies_to_source_node_ids"))
    source_node_id = _metadata_string(attacker_context.metadata, "source_node_id")
    if source_ids and source_node_id not in source_ids:
        return False

    edge_types = _string_tuple(metadata.get("applies_to_edge_types"))
    edge_type = _metadata_string(attacker_context.metadata, "edge_type")
    if edge_types and edge_type not in edge_types:
        return False

    if effect.affected_edge_ids:
        edge_id = _metadata_string(attacker_context.metadata, "edge_id")
        return edge_id in effect.affected_edge_ids

    return True


def _base_success_probability(
    context: _PrimitiveContext,
    action: Action,
    edge: GraphEdge | None,
    config: TransitionEvaluationConfig,
) -> tuple[float, str]:
    value = _first_number(context.metadata, _SUCCESS_PROBABILITY_KEYS)
    if value is not None:
        return clamp_probability(value), "base success probability came from attacker candidate metadata"

    value = _first_number(action.parameters, _SUCCESS_PROBABILITY_KEYS)
    if value is not None:
        return clamp_probability(value), "base success probability came from attacker action parameters"

    if edge is not None:
        value = _first_number(edge.parameters, _SUCCESS_PROBABILITY_KEYS)
        if value is not None:
            return clamp_probability(value), f"base success probability came from graph edge '{edge.id}'"

    return config.default_success_probability, "base success probability used configured default"


def _detection_probability(
    context: _PrimitiveContext,
    action: Action,
    edge: GraphEdge | None,
    config: TransitionEvaluationConfig,
) -> tuple[float, str]:
    value = _first_number(context.metadata, _DETECTION_PROBABILITY_KEYS)
    if value is not None:
        return clamp_probability(value), "detection probability came from attacker candidate metadata"

    value = _first_number(action.parameters, _DETECTION_PROBABILITY_KEYS)
    if value is not None:
        return clamp_probability(value), "detection probability came from attacker action parameters"

    if edge is not None:
        value = _first_number(edge.parameters, _DETECTION_PROBABILITY_KEYS)
        if value is not None:
            return clamp_probability(value), f"detection probability came from graph edge '{edge.id}'"

    return config.default_detection_probability, "detection probability used configured default"


def _access_factor(belief: BeliefState, node_id: str | None, config: TransitionEvaluationConfig) -> float:
    if node_id is None or node_id not in belief.access_belief:
        return config.default_access_factor
    distribution = belief.access_belief[node_id]
    return sum(
        distribution.probability_for(level) * config.access_factors.get(level, config.default_access_factor)
        for level in config.access_factors
    )


def _predicted_compromise_changes(
    belief: BeliefState,
    attacker_results: tuple[AttackerActionTransitionResult, ...],
) -> tuple[PredictedCompromiseChange, ...]:
    changes: list[PredictedCompromiseChange] = []
    for result in attacker_results:
        try:
            current = compromised_probability(belief, result.target_id)
        except MissingAccessBeliefError:
            continue
        delta = (1.0 - current) * result.success_probability_estimate
        changes.append(
            PredictedCompromiseChange(
                node_id=result.target_id,
                current_compromise_probability=current,
                success_probability_estimate=result.success_probability_estimate,
                delta_probability_estimate=delta,
                reason=(
                    f"attacker action '{result.action_id}' may increase compromise belief for '{result.target_id}' "
                    "in a later prediction step"
                ),
            )
        )
    return tuple(sorted(changes, key=lambda item: item.node_id))


def _bundle_contexts(
    bundle: DefenderActionBundleCandidate | AttackerActionBundleCandidate,
    candidates: Sequence[DefenderActionCandidate | AttackerActionCandidate]
    | Mapping[str, DefenderActionCandidate | AttackerActionCandidate]
    | None,
    actor: Actor,
) -> tuple[_PrimitiveContext, ...]:
    if candidates is None:
        candidate_map: Mapping[str, DefenderActionCandidate | AttackerActionCandidate] = {}
    elif isinstance(candidates, Mapping):
        candidate_map = candidates
    else:
        candidate_map = {candidate.candidate_id: candidate for candidate in candidates}

    contexts: list[_PrimitiveContext] = []
    candidate_metadata = bundle.metadata.get("candidate_metadata")
    if not isinstance(candidate_metadata, Mapping):
        candidate_metadata = {}

    for index, candidate_id in enumerate(bundle.candidate_ids):
        candidate = candidate_map.get(candidate_id)
        if candidate is not None:
            contexts.append(
                _PrimitiveContext(
                    candidate_id=candidate.candidate_id,
                    action_id=candidate.action_id,
                    target_id=candidate.target_id,
                    actor=actor,
                    metadata=dict(candidate.metadata),
                )
            )
            continue

        if index >= len(bundle.action_ids) or index >= len(bundle.target_ids):
            raise MissingTransitionCandidateError(
                f"Bundle '{bundle.bundle_id}' cannot resolve primitive candidate '{candidate_id}'."
            )
        metadata = candidate_metadata.get(candidate_id, {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        contexts.append(
            _PrimitiveContext(
                candidate_id=candidate_id,
                action_id=bundle.action_ids[index],
                target_id=bundle.target_ids[index],
                actor=actor,
                metadata=dict(metadata),
            )
        )

    return tuple(contexts)


def _context_edge(graph: IncidentGraph, context: _PrimitiveContext) -> GraphEdge | None:
    edge_id = _metadata_string(context.metadata, "edge_id")
    if edge_id is None:
        return None
    return graph.edges.get(edge_id)


def _affected_edges(
    graph: IncidentGraph,
    context: _PrimitiveContext,
    parameters: Mapping[str, Any],
) -> tuple[str, ...]:
    explicit_ids = {
        *_string_tuple(parameters.get("edge_ids")),
        *_string_tuple(parameters.get("affected_edge_ids")),
        *_string_tuple(parameters.get("blocked_edge_ids")),
        *_string_tuple(parameters.get("reduced_edge_ids")),
    }
    edge_types = {EdgeType(value) for value in _string_tuple(parameters.get("edge_types")) if _is_edge_type(value)}
    edge_filter = _metadata_string(parameters, "edge_filter")

    affected: set[str] = {edge_id for edge_id in explicit_ids if edge_id in graph.edges}
    if edge_types:
        affected.update(edge.id for edge in graph.edges.values() if edge.type in edge_types)
    if edge_filter in {"incident_edges", "incident_related_edges", "target_incident_edges"}:
        affected.update(edge.id for edge in graph.incident_edges(context.target_id))
    if edge_filter == "attacker_edge":
        edge_id = _metadata_string(context.metadata, "edge_id")
        if edge_id in graph.edges:
            affected.add(edge_id)
    return tuple(sorted(affected))


def _applicability_metadata(parameters: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "applies_to_action_ids",
        "applies_to_categories",
        "applies_to_target_ids",
        "applies_to_source_node_ids",
        "applies_to_edge_types",
    )
    return {key: parameters[key] for key in keys if key in parameters}


def _aggregate_any_probability(probabilities: Iterable[float]) -> float:
    inverse = 1.0
    for probability in probabilities:
        inverse *= 1.0 - clamp_probability(probability)
    return clamp_probability(1.0 - inverse)


def _effect_declared_type(parameters: Mapping[str, Any]) -> str | None:
    return _metadata_string(parameters, "type") or _metadata_string(parameters, "effect_type")


def _first_number(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool) or not isinstance(value, Real):
            continue
        return float(value)
    return None


def _metadata_string(mapping: Mapping[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    if isinstance(value, str) and value:
        return value
    return None


def _string_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Iterable):
        return tuple(item for item in value if isinstance(item, str))
    return ()


def _is_edge_type(value: str) -> bool:
    try:
        EdgeType(value)
    except ValueError:
        return False
    return True


def _action_category(action: Action, context: _PrimitiveContext) -> str | None:
    candidate_category = _metadata_string(context.metadata, "action_category")
    if candidate_category is not None:
        return candidate_category
    return _metadata_string(action.parameters, "category")


def _unsupported_effect(
    context: _PrimitiveContext,
    effect_type: str,
    reason: str,
    parameters: Mapping[str, Any],
) -> UnsupportedTransitionEffect:
    return UnsupportedTransitionEffect(
        actor=context.actor.value,
        candidate_id=context.candidate_id,
        action_id=context.action_id,
        effect_type=effect_type,
        reason=reason,
        parameters=dict(parameters),
    )


def _defender_effect_sort_key(effect: DefenderTransitionEffect) -> tuple[str, str, str]:
    return (effect.candidate_id, effect.effect_type, ",".join(effect.affected_edge_ids))


def _unsupported_sort_key(effect: UnsupportedTransitionEffect) -> tuple[str, str, str, str]:
    return (effect.actor, effect.candidate_id, effect.action_id, effect.reason)
