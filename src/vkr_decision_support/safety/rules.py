"""Explicit safety rules for defender primitive candidates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

from vkr_decision_support.candidates import DefenderActionCandidate
from vkr_decision_support.domain import Action, Criticality, EdgeType, GraphNode, NodeType, SafetyPolicy, SafetyStatus
from vkr_decision_support.graph import IncidentGraph
from vkr_decision_support.safety.errors import UnsupportedSafetyRuleConditionError
from vkr_decision_support.safety.model import SafetyEvaluationConfig, SafetyReason


@dataclass(frozen=True, slots=True)
class SafetyRuleContext:
    candidate: DefenderActionCandidate
    action: Action
    target: GraphNode
    graph: IncidentGraph
    config: SafetyEvaluationConfig
    policy: SafetyPolicy | None = None


def evaluate_primitive_rules(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    """Evaluate the supported explicit safety rules for one candidate."""

    reasons: list[SafetyReason] = []
    reasons.extend(_explicit_status_reasons(context))
    reasons.extend(_parameter_flag_reasons(context))
    reasons.extend(_action_constraint_reasons(context))
    reasons.extend(_cost_threshold_reasons(context))
    reasons.extend(_critical_target_reasons(context))
    reasons.extend(_policy_reasons(context))
    return tuple(reasons)


def _explicit_status_reasons(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    reasons: list[SafetyReason] = []
    sources = (
        ("candidate_metadata", context.candidate.metadata, 10, "Candidate metadata"),
        ("action_parameters", context.action.parameters, 20, "Action parameters"),
    )
    for source_id, values, order, source_label in sources:
        status = _explicit_safety_status(values)
        if status is not None:
            reasons.append(
                _reason(
                    rule_id=f"{source_id}.safety_status",
                    status=status,
                    message=(
                        f"{source_label} explicitly marks action '{context.action.id}' "
                        f"on target '{context.target.id}' as {status.value}."
                    ),
                    source=source_id,
                    order=order,
                )
            )

        if _truthy(values, ("blocked", "safety_blocked", "block_auto_execution")):
            reasons.append(
                _reason(
                    rule_id=f"{source_id}.blocked",
                    status=SafetyStatus.BLOCKED,
                    message=(
                        f"{source_label} blocks action '{context.action.id}' "
                        f"on target '{context.target.id}'."
                    ),
                    source=source_id,
                    order=order + 1,
                )
            )

        if _truthy(values, ("requires_approval", "approval_required", "safety_requires_approval")):
            reasons.append(
                _reason(
                    rule_id=f"{source_id}.requires_approval",
                    status=SafetyStatus.REQUIRES_APPROVAL,
                    message=(
                        f"{source_label} requires approval for action '{context.action.id}' "
                        f"on target '{context.target.id}'."
                    ),
                    source=source_id,
                    order=order + 2,
                )
            )

    return tuple(reasons)


def _parameter_flag_reasons(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    reasons: list[SafetyReason] = []
    if _truthy(
        context.action.parameters,
        ("hard_to_reverse", "hard_to_undo", "difficult_to_reverse"),
    ) or _truthy(
        context.candidate.metadata,
        ("hard_to_reverse", "hard_to_undo", "difficult_to_reverse"),
    ):
        reasons.append(
            _reason(
                rule_id="hard_to_reverse.requires_approval",
                status=SafetyStatus.REQUIRES_APPROVAL,
                message=(
                    f"Action '{context.action.id}' on target '{context.target.id}' "
                    "is marked as hard to reverse and requires approval."
                ),
                source="action_or_candidate_metadata",
                order=30,
            )
        )

    if _truthy(
        context.action.parameters,
        ("evidence_destructive", "may_destroy_evidence", "evidence_loss_high"),
    ) or _truthy(
        context.candidate.metadata,
        ("evidence_destructive", "may_destroy_evidence", "evidence_loss_high"),
    ):
        reasons.append(
            _reason(
                rule_id="evidence_destructive.requires_approval",
                status=SafetyStatus.REQUIRES_APPROVAL,
                message=(
                    f"Action '{context.action.id}' on target '{context.target.id}' "
                    "is marked as evidence-destructive and requires approval."
                ),
                source="action_or_candidate_metadata",
                order=31,
            )
        )

    return tuple(reasons)


def _action_constraint_reasons(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    reasons: list[SafetyReason] = []
    for index, constraint in enumerate(context.action.safety_constraints):
        if not isinstance(constraint, Mapping):
            continue

        constraint_type = _normalized_token(constraint.get("type"))
        order = 40 + index
        reason = _constraint_reason_text(constraint)
        if constraint_type in {"blocked", "block", "explicit_blocked"}:
            reasons.append(
                _reason(
                    rule_id=f"action_constraint.{index}.blocked",
                    status=SafetyStatus.BLOCKED,
                    message=reason
                    or f"Action safety constraint blocks '{context.action.id}' on target '{context.target.id}'.",
                    source="action_safety_constraints",
                    order=order,
                )
            )
            continue

        if constraint_type in {"requires_approval", "approval_required", "explicit_requires_approval"}:
            reasons.append(
                _reason(
                    rule_id=f"action_constraint.{index}.requires_approval",
                    status=SafetyStatus.REQUIRES_APPROVAL,
                    message=reason
                    or (
                        f"Action safety constraint requires approval for '{context.action.id}' "
                        f"on target '{context.target.id}'."
                    ),
                    source="action_safety_constraints",
                    order=order,
                )
            )
            continue

        if constraint_type in {"requires_approval_if_critical", "critical_target_requires_approval"}:
            if _target_is_critical(context):
                reasons.append(
                    _reason(
                        rule_id=f"action_constraint.{index}.critical_requires_approval",
                        status=SafetyStatus.REQUIRES_APPROVAL,
                        message=reason
                        or (
                            f"Action '{context.action.id}' on critical target '{context.target.id}' "
                            "requires approval."
                        ),
                        source="action_safety_constraints",
                        order=order,
                    )
                )
            continue

        if constraint_type in {"blocked_if_critical", "critical_target_blocked"}:
            if _target_is_critical(context):
                reasons.append(
                    _reason(
                        rule_id=f"action_constraint.{index}.critical_blocked",
                        status=SafetyStatus.BLOCKED,
                        message=reason
                        or (
                            f"Action '{context.action.id}' on critical target '{context.target.id}' "
                            "is blocked."
                        ),
                        source="action_safety_constraints",
                        order=order,
                    )
                )
            continue

        if constraint_type in {"requires_approval_if_high_downtime", "high_downtime_requires_approval"}:
            threshold = _first_number(
                constraint,
                ("threshold", "value", "downtime_cost_gte", "high_downtime_cost_threshold"),
            )
            if threshold is None:
                threshold = context.config.high_downtime_cost_threshold
            downtime_cost = _downtime_cost(context)
            if threshold is not None and downtime_cost is not None and downtime_cost >= threshold:
                reasons.append(
                    _reason(
                        rule_id=f"action_constraint.{index}.high_downtime",
                        status=SafetyStatus.REQUIRES_APPROVAL,
                        message=reason
                        or (
                            f"Action '{context.action.id}' has downtime cost {downtime_cost:g}, "
                            f"meeting approval threshold {threshold:g}."
                        ),
                        source="action_safety_constraints",
                        order=order,
                        metadata={"downtime_cost": downtime_cost, "threshold": threshold},
                    )
                )
            continue

        if constraint_type in {
            "requires_approval_if_high_evidence_loss_risk",
            "high_evidence_loss_requires_approval",
        }:
            threshold = _first_number(
                constraint,
                ("threshold", "value", "evidence_loss_risk_gte", "high_evidence_loss_risk_threshold"),
            )
            if threshold is None:
                threshold = context.config.high_evidence_loss_risk_threshold
            evidence_loss_risk = _evidence_loss_risk(context)
            if (
                threshold is not None
                and evidence_loss_risk is not None
                and evidence_loss_risk >= threshold
            ):
                reasons.append(
                    _reason(
                        rule_id=f"action_constraint.{index}.high_evidence_loss",
                        status=SafetyStatus.REQUIRES_APPROVAL,
                        message=reason
                        or (
                            f"Action '{context.action.id}' has evidence loss risk {evidence_loss_risk:g}, "
                            f"meeting approval threshold {threshold:g}."
                        ),
                        source="action_safety_constraints",
                        order=order,
                        metadata={"evidence_loss_risk": evidence_loss_risk, "threshold": threshold},
                    )
                )
            continue

    return tuple(reasons)


def _cost_threshold_reasons(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    reasons: list[SafetyReason] = []
    downtime_threshold = _first_number(
        context.action.parameters,
        (
            "high_downtime_cost_threshold",
            "downtime_cost_requires_approval_threshold",
            "downtime_cost_gte_requires_approval",
        ),
    )
    if downtime_threshold is None:
        downtime_threshold = context.config.high_downtime_cost_threshold
    downtime_cost = _downtime_cost(context)
    if downtime_threshold is not None and downtime_cost is not None and downtime_cost >= downtime_threshold:
        reasons.append(
            _reason(
                rule_id="cost.high_downtime_requires_approval",
                status=SafetyStatus.REQUIRES_APPROVAL,
                message=(
                    f"Action '{context.action.id}' has downtime cost {downtime_cost:g}, "
                    f"meeting approval threshold {downtime_threshold:g}."
                ),
                source="safety_config",
                order=50,
                metadata={"downtime_cost": downtime_cost, "threshold": downtime_threshold},
            )
        )

    evidence_threshold = _first_number(
        context.action.parameters,
        (
            "high_evidence_loss_risk_threshold",
            "evidence_loss_risk_requires_approval_threshold",
            "evidence_loss_risk_gte_requires_approval",
        ),
    )
    if evidence_threshold is None:
        evidence_threshold = context.config.high_evidence_loss_risk_threshold
    evidence_loss_risk = _evidence_loss_risk(context)
    if (
        evidence_threshold is not None
        and evidence_loss_risk is not None
        and evidence_loss_risk >= evidence_threshold
    ):
        reasons.append(
            _reason(
                rule_id="cost.high_evidence_loss_requires_approval",
                status=SafetyStatus.REQUIRES_APPROVAL,
                message=(
                    f"Action '{context.action.id}' has evidence loss risk {evidence_loss_risk:g}, "
                    f"meeting approval threshold {evidence_threshold:g}."
                ),
                source="safety_config",
                order=51,
                metadata={"evidence_loss_risk": evidence_loss_risk, "threshold": evidence_threshold},
            )
        )

    return tuple(reasons)


def _critical_target_reasons(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    if not _target_is_critical(context):
        return ()

    status = _critical_target_status(context)
    if status is None:
        return ()

    return (
        _reason(
            rule_id="critical_target.configured_status",
            status=status,
            message=(
                f"Action '{context.action.id}' on critical target '{context.target.id}' "
                f"is {status.value} by safety configuration."
            ),
            source="safety_config",
            order=60,
            metadata={"target_criticality": context.target.criticality.value},
        ),
    )


def _policy_reasons(context: SafetyRuleContext) -> tuple[SafetyReason, ...]:
    if context.policy is None:
        return ()

    reasons: list[SafetyReason] = []
    for index, rule in enumerate(sorted(context.policy.rules, key=lambda item: item.id)):
        if rule.action_id is not None and rule.action_id != context.action.id:
            continue
        if not _policy_condition_matches(rule.id, rule.condition, context):
            continue

        reasons.append(
            _reason(
                rule_id=f"policy.{rule.id}",
                status=rule.result,
                message=rule.reason,
                source="safety_policy",
                order=70 + index,
            )
        )

    return tuple(reasons)


def _policy_condition_matches(
    rule_id: str,
    condition: Mapping[str, Any],
    context: SafetyRuleContext,
) -> bool:
    for key, expected in condition.items():
        if key == "target_criticality":
            if not _matches_value(expected, context.target.criticality.value):
                return False
            continue

        if key == "target_type":
            if not _matches_value(expected, context.target.type.value):
                return False
            continue

        if key == "supports_service":
            if bool(expected) != _target_supports_service(context.graph, context.target):
                return False
            continue

        if key == "downtime_cost_gte":
            threshold = _condition_number(rule_id, key, expected)
            downtime_cost = _downtime_cost(context)
            if downtime_cost is None or downtime_cost < threshold:
                return False
            continue

        if key == "evidence_loss_risk_gte":
            threshold = _condition_number(rule_id, key, expected)
            evidence_loss_risk = _evidence_loss_risk(context)
            if evidence_loss_risk is None or evidence_loss_risk < threshold:
                return False
            continue

        if key == "action_category":
            category = _action_category(context)
            if category is None or not _matches_value(expected, category):
                return False
            continue

        if key == "target_tag":
            tags = set(context.target.tags)
            expected_values = _string_values(expected)
            if not expected_values.intersection(tags):
                return False
            continue

        if key == "target_attribute_equals":
            if not _mapping_equals(context.target.attributes, expected):
                return False
            continue

        if key == "action_parameter_equals":
            if not _mapping_equals(context.action.parameters, expected):
                return False
            continue

        if key == "candidate_metadata_equals":
            if not _mapping_equals(context.candidate.metadata, expected):
                return False
            continue

        raise UnsupportedSafetyRuleConditionError(
            f"Unsupported safety rule condition '{key}' in rule '{rule_id}'."
        )

    return True


def _critical_target_status(context: SafetyRuleContext) -> SafetyStatus | None:
    metadata_status = _status_value(
        context.candidate.metadata.get("critical_target_safety_status")
        or context.candidate.metadata.get("critical_target_status")
    )
    if metadata_status is not None:
        return metadata_status

    parameter_status = _status_value(
        context.action.parameters.get("critical_target_safety_status")
        or context.action.parameters.get("critical_target_status")
    )
    if parameter_status is not None:
        return parameter_status

    action_status = context.config.critical_target_action_statuses.get(context.action.id)
    if action_status is not None:
        return action_status

    category = _action_category(context)
    if category is None:
        return None
    return context.config.critical_target_category_statuses.get(category)


def _target_is_critical(context: SafetyRuleContext) -> bool:
    return context.target.criticality in context.config.critical_target_criticalities


def _target_supports_service(graph: IncidentGraph, target: GraphNode) -> bool:
    if target.type is NodeType.SERVICE:
        return True

    if target.type is not NodeType.HOST:
        return False

    for edge in graph.incident_edges(target.id):
        if not edge.active or edge.type is not EdgeType.HOST_SUPPORTS_SERVICE:
            continue
        if edge.source == target.id:
            other_node = graph.get_node(edge.target)
        else:
            other_node = graph.get_node(edge.source)
        if other_node.type is NodeType.SERVICE:
            return True
    return False


def _downtime_cost(context: SafetyRuleContext) -> float | None:
    candidate_value = _first_number(context.candidate.metadata, ("downtime_cost", "downtime_risk"))
    if candidate_value is not None:
        return candidate_value
    return _number_or_none(context.action.costs.downtime_cost)


def _evidence_loss_risk(context: SafetyRuleContext) -> float | None:
    candidate_value = _first_number(
        context.candidate.metadata,
        ("evidence_loss_risk", "evidence_risk", "evidence_loss"),
    )
    if candidate_value is not None:
        return candidate_value
    return _number_or_none(context.action.costs.evidence_loss_risk)


def _explicit_safety_status(values: Mapping[str, Any]) -> SafetyStatus | None:
    status = _status_value(values.get("safety_status"))
    if status is not None:
        return status

    safety = values.get("safety")
    if isinstance(safety, Mapping):
        return _status_value(safety.get("status"))
    return None


def _status_value(value: Any) -> SafetyStatus | None:
    if value is None:
        return None
    try:
        return SafetyStatus(value)
    except ValueError:
        return None


def _truthy(values: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    return any(values.get(key) is True for key in keys)


def _first_number(values: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        number = _number_or_none(values.get(key))
        if number is not None:
            return number
    return None


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    return float(value)


def _condition_number(rule_id: str, key: str, value: Any) -> float:
    number = _number_or_none(value)
    if number is None:
        raise UnsupportedSafetyRuleConditionError(
            f"Safety rule '{rule_id}' condition '{key}' must be numeric."
        )
    return number


def _matches_value(expected: Any, actual: str) -> bool:
    return actual in _string_values(expected)


def _string_values(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Iterable):
        return {item for item in value if isinstance(item, str)}
    return set()


def _mapping_equals(actual: Mapping[str, Any], expected: Any) -> bool:
    if not isinstance(expected, Mapping):
        return False
    return all(actual.get(key) == value for key, value in expected.items())


def _action_category(context: SafetyRuleContext) -> str | None:
    candidate_category = context.candidate.metadata.get(
        "action_category",
        context.candidate.metadata.get("category"),
    )
    if isinstance(candidate_category, str) and candidate_category:
        return candidate_category

    action_category = context.action.parameters.get("category")
    if isinstance(action_category, str) and action_category:
        return action_category
    return None


def _constraint_reason_text(constraint: Mapping[str, Any]) -> str | None:
    reason = constraint.get("reason")
    if isinstance(reason, str) and reason:
        return reason
    return None


def _normalized_token(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().casefold()


def _reason(
    *,
    rule_id: str,
    status: SafetyStatus,
    message: str,
    source: str,
    order: int,
    metadata: Mapping[str, Any] | None = None,
) -> SafetyReason:
    return SafetyReason(
        rule_id=rule_id,
        status=status,
        message=message,
        source=source,
        sort_key=(order, rule_id, message),
        metadata=dict(metadata or {}),
    )
