"""Primitive attacker candidate generation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

from vkr_decision_support.actions import ActionCatalog
from vkr_decision_support.belief import MissingAccessBeliefError, compromised_probability
from vkr_decision_support.candidates.model import (
    AttackerActionCandidate,
    AttackerCandidateGenerationConfig,
    CandidateApplicabilityStatus,
)
from vkr_decision_support.domain import Action, Actor, BeliefState, EdgeType, GraphEdge, GraphNode, NodeType
from vkr_decision_support.graph import IncidentGraph


@dataclass(frozen=True, slots=True)
class _TargetContext:
    target: GraphNode
    reasons: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PreconditionEvaluation:
    status: CandidateApplicabilityStatus
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def generate_attacker_candidates(
    graph: IncidentGraph,
    belief: BeliefState,
    catalog: ActionCatalog,
    config: AttackerCandidateGenerationConfig | None = None,
) -> list[AttackerActionCandidate]:
    """Generate structural primitive attacker action-target candidates.

    The generator only uses configured attacker actions, graph structure and
    existing belief values. It does not build bundles, score utility, run
    softmax, or apply transition/observation effects.
    """

    candidate_config = config or AttackerCandidateGenerationConfig()
    candidates: list[AttackerActionCandidate] = []

    for action in catalog.attacker_actions():
        if action.actor is not Actor.ATTACKER:
            continue

        for target_context in _discover_targets(action, graph, belief, candidate_config):
            reasons = [
                "target type matches action target type",
                "target is present in incident graph",
                *target_context.reasons,
            ]
            metadata = {
                "action_name": action.name,
                "action_category": action.parameters.get("category"),
                "target_display_name": target_context.target.display_name,
                "resource_cost": action.costs.resource_cost,
                "operational_cost": action.costs.operational_cost,
                "downtime_cost": action.costs.downtime_cost,
                "evidence_loss_risk": action.costs.evidence_loss_risk,
                "total_cost": action.total_cost,
                **target_context.metadata,
            }

            precondition_evaluation = _evaluate_preconditions(
                action,
                target_context.target,
                graph,
                belief,
                candidate_config,
                metadata,
            )
            reasons.extend(precondition_evaluation.reasons)
            metadata.update(precondition_evaluation.metadata)

            candidates.append(
                AttackerActionCandidate(
                    candidate_id=_candidate_id(action.id, target_context.target.id, metadata),
                    action_id=action.id,
                    target_id=target_context.target.id,
                    target_type=target_context.target.type,
                    applicability_status=precondition_evaluation.status,
                    reasons=tuple(reasons),
                    metadata=metadata,
                )
            )

    return candidates


def _discover_targets(
    action: Action,
    graph: IncidentGraph,
    belief: BeliefState,
    config: AttackerCandidateGenerationConfig,
) -> tuple[_TargetContext, ...]:
    contexts: list[_TargetContext] = []
    seen: set[tuple[str, str | None, str | None]] = set()

    for context in _direct_belief_targets(action, graph, belief, config):
        _append_context(contexts, seen, context)

    for context in _edge_supported_targets(action, graph, belief, config):
        _append_context(contexts, seen, context)

    return tuple(contexts)


def _direct_belief_targets(
    action: Action,
    graph: IncidentGraph,
    belief: BeliefState,
    config: AttackerCandidateGenerationConfig,
) -> Iterable[_TargetContext]:
    for target in graph.nodes_by_type(action.target_type):
        if target.type is NodeType.IOC:
            probability = _ioc_malicious_probability(belief, target.id)
            threshold = _action_probability_parameter(
                action,
                "min_ioc_malicious_probability",
                default=config.min_ioc_malicious_probability,
            )
            if _probability_meets_threshold(probability, threshold):
                yield _TargetContext(
                    target=target,
                    reasons=("IOC malicious probability above threshold",),
                    metadata={
                        "belief_probability_kind": "ioc_malicious_probability",
                        "belief_probability": probability,
                        "belief_threshold": threshold,
                        "target_discovery": "direct_belief",
                    },
                )
            continue

        probability = _node_compromise_probability(belief, target.id)
        threshold = _action_probability_parameter(
            action,
            "min_compromise_probability",
            default=config.min_compromise_probability,
        )
        if probability is not None and probability >= threshold:
            yield _TargetContext(
                target=target,
                reasons=("target compromise probability above threshold",),
                metadata={
                    "belief_probability_kind": "compromise_probability",
                    "belief_probability": probability,
                    "belief_threshold": threshold,
                    "target_discovery": "direct_belief",
                },
            )


def _edge_supported_targets(
    action: Action,
    graph: IncidentGraph,
    belief: BeliefState,
    config: AttackerCandidateGenerationConfig,
) -> Iterable[_TargetContext]:
    edge_types = _allowed_edge_types(action)
    if not edge_types:
        return

    for edge in graph.edges.values():
        if not edge.active or edge.type not in edge_types:
            continue

        source = graph.get_node(edge.source)
        target = graph.get_node(edge.target)
        if target.type is not action.target_type:
            continue

        source_probability = _node_compromise_probability(belief, source.id)
        source_threshold = _action_probability_parameter(
            action,
            "min_source_compromise_probability",
            default=config.min_source_compromise_probability,
        )
        edge_usage_probability = _edge_usage_probability(belief, edge.id)
        edge_threshold = _action_probability_parameter(
            action,
            "min_edge_usage_probability",
            default=config.min_edge_usage_probability,
        )
        if not _source_or_edge_is_relevant(source_probability, source_threshold, edge_usage_probability, edge_threshold):
            continue

        metadata: dict[str, Any] = {
            "source_node_id": source.id,
            "source_node_type": source.type.value,
            "edge_id": edge.id,
            "edge_type": edge.type.value,
            "edge_confidence": edge.confidence,
            "edge_usage_probability": edge_usage_probability,
            "edge_usage_threshold": edge_threshold,
            "source_compromise_probability": source_probability,
            "source_compromise_threshold": source_threshold,
            "target_discovery": "graph_edge",
        }
        reasons = ["target reachable from suspicious source via graph edge"]
        if source_probability is not None and source_probability >= source_threshold:
            reasons.append("source compromise probability above threshold")
        if edge_usage_probability is not None and edge_usage_probability >= edge_threshold:
            reasons.append("edge usage probability above threshold")

        yield _TargetContext(
            target=target,
            reasons=tuple(reasons),
            metadata=metadata,
        )


def _evaluate_preconditions(
    action: Action,
    target: GraphNode,
    graph: IncidentGraph,
    belief: BeliefState,
    config: AttackerCandidateGenerationConfig,
    context_metadata: Mapping[str, Any],
) -> _PreconditionEvaluation:
    reasons: list[str] = []
    metadata: dict[str, Any] = {}

    for precondition in action.preconditions:
        if not isinstance(precondition, Mapping):
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                reasons=("unsupported precondition format",),
                metadata={"unsupported_precondition": precondition},
            )

        precondition_type = precondition.get("type")
        if precondition_type == "target_exists":
            if target.id in graph.nodes:
                reasons.append("precondition target_exists satisfied")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition target_exists failed",),
            )

        if precondition_type == "target_is_relevant":
            reasons.append("precondition target_is_relevant satisfied by candidate discovery")
            continue

        if precondition_type == "target_type_matches":
            if target.type == action.target_type:
                reasons.append("precondition target type satisfied")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition target type failed",),
                metadata={"expected_target_type": action.target_type.value},
            )

        if precondition_type == "target_type_is":
            expected_type = _precondition_target_type(precondition)
            if expected_type is None:
                return _PreconditionEvaluation(
                    status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                    reasons=("unsupported target_type precondition format",),
                    metadata={"unsupported_precondition": dict(precondition)},
                )
            if target.type == expected_type:
                reasons.append("precondition target type satisfied")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition target type failed",),
                metadata={"expected_target_type": expected_type.value},
            )

        if precondition_type == "min_compromise_probability":
            threshold = _numeric_precondition_value(precondition)
            if threshold is None:
                return _PreconditionEvaluation(
                    status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                    reasons=("unsupported min_compromise_probability precondition format",),
                    metadata={"unsupported_precondition": dict(precondition)},
                )
            probability = _node_compromise_probability(belief, target.id)
            metadata["precondition_min_compromise_probability"] = threshold
            metadata["precondition_compromise_probability"] = probability
            if probability is not None and probability >= threshold:
                reasons.append("precondition compromise probability above threshold")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition compromise probability below threshold",),
                metadata=metadata,
            )

        if precondition_type == "min_source_compromise_probability":
            threshold = _numeric_precondition_value(precondition)
            source_node_id = context_metadata.get("source_node_id")
            probability = _node_compromise_probability(belief, str(source_node_id)) if source_node_id else None
            metadata["precondition_min_source_compromise_probability"] = threshold
            metadata["precondition_source_compromise_probability"] = probability
            if threshold is None or source_node_id is None:
                return _PreconditionEvaluation(
                    status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                    reasons=("unsupported min_source_compromise_probability precondition format",),
                    metadata={"unsupported_precondition": dict(precondition)},
                )
            if probability is not None and probability >= threshold:
                reasons.append("precondition source compromise probability above threshold")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition source compromise probability below threshold",),
                metadata=metadata,
            )

        if precondition_type == "min_ioc_malicious_probability":
            threshold = _numeric_precondition_value(precondition)
            if threshold is None:
                return _PreconditionEvaluation(
                    status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                    reasons=("unsupported min_ioc_malicious_probability precondition format",),
                    metadata={"unsupported_precondition": dict(precondition)},
                )
            probability = _ioc_malicious_probability(belief, target.id)
            metadata["precondition_min_ioc_malicious_probability"] = threshold
            metadata["precondition_ioc_malicious_probability"] = probability
            if probability is not None and probability >= threshold:
                reasons.append("precondition IOC malicious probability above threshold")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition IOC malicious probability below threshold",),
                metadata=metadata,
            )

        if precondition_type in {"edge_active", "active_edge"}:
            edge = _context_edge(graph, context_metadata)
            if edge is None:
                return _PreconditionEvaluation(
                    status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                    reasons=("precondition active edge missing",),
                )
            if edge.active:
                reasons.append("precondition active edge satisfied")
                continue
            return _PreconditionEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition active edge failed",),
            )

        return _PreconditionEvaluation(
            status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
            reasons=("unsupported precondition skipped",),
            metadata={"unsupported_precondition": dict(precondition)},
        )

    return _PreconditionEvaluation(
        status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=tuple(reasons),
        metadata=metadata,
    )


def _allowed_edge_types(action: Action) -> tuple[EdgeType, ...]:
    explicit_types = _explicit_edge_types(action)
    if explicit_types:
        return explicit_types

    if action.target_type is NodeType.HOST:
        return (
            EdgeType.ACCOUNT_HAS_ACCESS_TO_HOST,
            EdgeType.ACCOUNT_LOGGED_INTO_HOST,
            EdgeType.HOST_COMMUNICATES_WITH_HOST,
            EdgeType.POSSIBLE_ATTACK_TRANSITION,
        )
    if action.target_type is NodeType.IOC:
        return (EdgeType.HOST_CONNECTED_TO_IOC, EdgeType.POSSIBLE_ATTACK_TRANSITION)
    if action.target_type is NodeType.SERVICE:
        return (
            EdgeType.HOST_SUPPORTS_SERVICE,
            EdgeType.ACCOUNT_CAN_ACCESS_SERVICE,
            EdgeType.SERVICE_DEPENDS_ON_SERVICE,
            EdgeType.POSSIBLE_ATTACK_TRANSITION,
        )
    if action.target_type is NodeType.DATA_ASSET:
        return (EdgeType.HOST_CONTAINS_DATA_ASSET, EdgeType.POSSIBLE_ATTACK_TRANSITION)
    if action.target_type is NodeType.SEGMENT:
        return (EdgeType.HOST_BELONGS_TO_SEGMENT, EdgeType.POSSIBLE_ATTACK_TRANSITION)
    return ()


def _explicit_edge_types(action: Action) -> tuple[EdgeType, ...]:
    raw_values = action.parameters.get("edge_types", action.parameters.get("graph_edge_types", ()))
    if isinstance(raw_values, str):
        raw_values = (raw_values,)
    if not isinstance(raw_values, Iterable):
        return ()

    edge_types: list[EdgeType] = []
    for raw_value in raw_values:
        try:
            edge_types.append(EdgeType(raw_value))
        except ValueError:
            continue
    return tuple(edge_types)


def _source_or_edge_is_relevant(
    source_probability: float | None,
    source_threshold: float,
    edge_usage_probability: float | None,
    edge_threshold: float,
) -> bool:
    return _probability_meets_threshold(
        source_probability,
        source_threshold,
    ) or _probability_meets_threshold(edge_usage_probability, edge_threshold)


def _probability_meets_threshold(probability: float | None, threshold: float) -> bool:
    if probability is None:
        return False
    if threshold <= 0.0:
        return probability > 0.0
    return probability >= threshold


def _node_compromise_probability(belief: BeliefState, node_id: str) -> float | None:
    try:
        return compromised_probability(belief, node_id)
    except MissingAccessBeliefError:
        return None


def _ioc_malicious_probability(belief: BeliefState, node_id: str) -> float | None:
    ioc_belief = belief.ioc_belief.get(node_id)
    if ioc_belief is None:
        return None
    return ioc_belief.malicious_probability


def _edge_usage_probability(belief: BeliefState, edge_id: str) -> float | None:
    edge_belief = belief.edge_usage_belief.get(edge_id)
    if edge_belief is None:
        return None
    return edge_belief.used_by_attacker_probability


def _append_context(
    contexts: list[_TargetContext],
    seen: set[tuple[str, str | None, str | None]],
    context: _TargetContext,
) -> None:
    key = (
        context.target.id,
        _metadata_string(context.metadata, "source_node_id"),
        _metadata_string(context.metadata, "edge_id"),
    )
    if key in seen:
        return
    seen.add(key)
    contexts.append(context)


def _candidate_id(action_id: str, target_id: str, metadata: Mapping[str, Any]) -> str:
    parts = [action_id]
    source_node_id = _metadata_string(metadata, "source_node_id")
    edge_id = _metadata_string(metadata, "edge_id")
    if source_node_id is not None:
        parts.append(source_node_id)
    parts.append(target_id)
    if edge_id is not None:
        parts.append(edge_id)
    return ":".join(parts)


def _metadata_string(metadata: Mapping[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if isinstance(value, str) and value:
        return value
    return None


def _context_edge(graph: IncidentGraph, metadata: Mapping[str, Any]) -> GraphEdge | None:
    edge_id = _metadata_string(metadata, "edge_id")
    if edge_id is None:
        return None
    return graph.edges.get(edge_id)


def _action_probability_parameter(action: Action, key: str, *, default: float) -> float:
    value = action.parameters.get(key, default)
    if isinstance(value, bool) or not isinstance(value, Real):
        return default
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        return default
    return probability


def _numeric_precondition_value(precondition: Mapping[str, Any]) -> float | None:
    for key in ("threshold", "value", "probability", "min_probability"):
        value = precondition.get(key)
        if isinstance(value, bool) or not isinstance(value, Real):
            continue
        probability = float(value)
        if 0.0 <= probability <= 1.0:
            return probability
    return None


def _precondition_target_type(precondition: Mapping[str, Any]) -> NodeType | None:
    raw_value = precondition.get("target_type", precondition.get("value"))
    if raw_value is None:
        return None
    try:
        return NodeType(raw_value)
    except ValueError:
        return None
