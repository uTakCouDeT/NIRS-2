"""Small applicability helpers for primitive defender candidates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

from vkr_decision_support.belief import MissingAccessBeliefError, compromised_probability
from vkr_decision_support.candidates.model import (
    CandidateApplicabilityStatus,
    DefenderCandidateGenerationConfig,
)
from vkr_decision_support.domain import Action, BeliefState, GraphNode, NodeType
from vkr_decision_support.graph import IncidentGraph


@dataclass(frozen=True, slots=True)
class ApplicabilityEvaluation:
    status: CandidateApplicabilityStatus
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def action_category(action: Action) -> str | None:
    category = action.parameters.get("category")
    if isinstance(category, str) and category:
        return category
    return None


def evaluate_preconditions(
    action: Action,
    target: GraphNode,
    graph: IncidentGraph,
    belief: BeliefState,
    config: DefenderCandidateGenerationConfig,
) -> ApplicabilityEvaluation:
    reasons: list[str] = []
    metadata: dict[str, Any] = {}

    for precondition in action.preconditions:
        if not isinstance(precondition, Mapping):
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                reasons=("unsupported precondition format",),
                metadata={"unsupported_precondition": precondition},
            )

        precondition_type = precondition.get("type")
        if precondition_type == "target_exists":
            if target.id in graph.nodes:
                reasons.append("precondition target_exists satisfied")
                continue
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition target_exists failed",),
            )

        if precondition_type == "target_is_relevant":
            reasons.append("precondition target_is_relevant satisfied by current graph scope")
            continue

        if precondition_type == "target_type_matches":
            if target.type == action.target_type:
                reasons.append("precondition target type satisfied")
                continue
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition target type failed",),
                metadata={"expected_target_type": action.target_type.value},
            )

        if precondition_type == "target_type_is":
            expected_type = _precondition_target_type(precondition)
            if expected_type is None:
                return ApplicabilityEvaluation(
                    status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                    reasons=("unsupported target_type precondition format",),
                    metadata={"unsupported_precondition": dict(precondition)},
                )
            if target.type == expected_type:
                reasons.append("precondition target type satisfied")
                continue
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition target type failed",),
                metadata={"expected_target_type": expected_type.value},
            )

        if precondition_type == "min_compromise_probability":
            threshold = _numeric_precondition_value(precondition)
            if threshold is None:
                return ApplicabilityEvaluation(
                    status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
                    reasons=("unsupported min_compromise_probability precondition format",),
                    metadata={"unsupported_precondition": dict(precondition)},
                )
            probability = _access_compromise_probability(belief, target.id)
            metadata["precondition_min_compromise_probability"] = threshold
            metadata["precondition_compromise_probability"] = probability
            if probability is not None and probability >= threshold:
                reasons.append("precondition compromise probability above threshold")
                continue
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition compromise probability below threshold",),
                metadata=metadata,
            )

        if precondition_type == "min_ioc_malicious_probability":
            threshold = _numeric_precondition_value(precondition)
            if threshold is None:
                return ApplicabilityEvaluation(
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
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.NOT_APPLICABLE,
                reasons=("precondition IOC malicious probability below threshold",),
                metadata=metadata,
            )

        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
            reasons=("unsupported precondition skipped",),
            metadata={"unsupported_precondition": dict(precondition)},
        )

    return ApplicabilityEvaluation(
        status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=tuple(reasons),
        metadata=metadata,
    )


def evaluate_belief_threshold(
    action: Action,
    target: GraphNode,
    belief: BeliefState,
    config: DefenderCandidateGenerationConfig,
) -> ApplicabilityEvaluation:
    category = action_category(action)
    metadata: dict[str, Any] = {"action_category": category}

    if target.type is NodeType.IOC:
        return _evaluate_ioc_threshold(action, target, belief, config, category, metadata)
    return _evaluate_compromise_threshold(action, target, belief, config, category, metadata)


def _evaluate_compromise_threshold(
    action: Action,
    target: GraphNode,
    belief: BeliefState,
    config: DefenderCandidateGenerationConfig,
    category: str | None,
    metadata: dict[str, Any],
) -> ApplicabilityEvaluation:
    threshold = _action_probability_parameter(
        action,
        "min_compromise_probability",
        default=config.min_compromise_probability,
    )
    probability = _access_compromise_probability(belief, target.id)
    metadata.update(
        {
            "belief_probability_kind": "compromise_probability",
            "belief_probability": probability,
            "belief_threshold": threshold,
        }
    )

    if probability is None:
        if _category_allows_weak_belief(category, config):
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.APPLICABLE,
                reasons=("investigative or monitoring action allowed despite missing belief evidence",),
                metadata=metadata,
            )
        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.NOT_APPLICABLE,
            reasons=("missing compromise belief for target",),
            metadata=metadata,
        )

    if probability >= threshold:
        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.APPLICABLE,
            reasons=("belief compromise probability above threshold",),
            metadata=metadata,
        )

    if _category_allows_weak_belief(category, config):
        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.APPLICABLE,
            reasons=("investigative or monitoring action allowed despite weak belief evidence",),
            metadata=metadata,
        )

    return ApplicabilityEvaluation(
        status=CandidateApplicabilityStatus.NOT_APPLICABLE,
        reasons=("belief compromise probability below threshold",),
        metadata=metadata,
    )


def _evaluate_ioc_threshold(
    action: Action,
    target: GraphNode,
    belief: BeliefState,
    config: DefenderCandidateGenerationConfig,
    category: str | None,
    metadata: dict[str, Any],
) -> ApplicabilityEvaluation:
    threshold = _action_probability_parameter(
        action,
        "min_ioc_malicious_probability",
        default=config.min_ioc_malicious_probability,
    )
    probability = _ioc_malicious_probability(belief, target.id)
    metadata.update(
        {
            "belief_probability_kind": "ioc_malicious_probability",
            "belief_probability": probability,
            "belief_threshold": threshold,
        }
    )

    if probability is None:
        if _category_allows_weak_belief(category, config):
            return ApplicabilityEvaluation(
                status=CandidateApplicabilityStatus.APPLICABLE,
                reasons=("investigative or monitoring action allowed despite missing IOC belief evidence",),
                metadata=metadata,
            )
        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.NOT_APPLICABLE,
            reasons=("missing IOC malicious belief for target",),
            metadata=metadata,
        )

    if probability >= threshold:
        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.APPLICABLE,
            reasons=("IOC malicious probability above threshold",),
            metadata=metadata,
        )

    if _category_allows_weak_belief(category, config):
        return ApplicabilityEvaluation(
            status=CandidateApplicabilityStatus.APPLICABLE,
            reasons=("investigative or monitoring action allowed despite weak IOC belief evidence",),
            metadata=metadata,
        )

    return ApplicabilityEvaluation(
        status=CandidateApplicabilityStatus.NOT_APPLICABLE,
        reasons=("IOC malicious probability below threshold",),
        metadata=metadata,
    )


def _access_compromise_probability(belief: BeliefState, target_id: str) -> float | None:
    try:
        return compromised_probability(belief, target_id)
    except MissingAccessBeliefError:
        return None


def _ioc_malicious_probability(belief: BeliefState, target_id: str) -> float | None:
    ioc_belief = belief.ioc_belief.get(target_id)
    if ioc_belief is None:
        return None
    return ioc_belief.malicious_probability


def _category_allows_weak_belief(
    category: str | None,
    config: DefenderCandidateGenerationConfig,
) -> bool:
    if category is None:
        return False
    normalized = category.casefold()
    return any(normalized == configured.casefold() for configured in config.belief_optional_categories)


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
