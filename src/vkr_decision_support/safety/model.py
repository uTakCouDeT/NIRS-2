"""Models for primitive and bundle safety evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

from vkr_decision_support.domain import Criticality, SafetyStatus
from vkr_decision_support.safety.errors import InvalidSafetyConfigError


_STATUS_RANK = {
    SafetyStatus.ALLOWED_AUTO: 0,
    SafetyStatus.REQUIRES_APPROVAL: 1,
    SafetyStatus.BLOCKED: 2,
}


@dataclass(frozen=True, slots=True)
class SafetyEvaluationConfig:
    """Small explicit configuration for safety checks.

    Thresholds are disabled by default so model coefficients are supplied by
    action metadata, policy config, or tests instead of being hidden in rules.
    """

    high_downtime_cost_threshold: float | None = None
    high_evidence_loss_risk_threshold: float | None = None
    critical_target_action_statuses: Mapping[str, SafetyStatus | str] = field(default_factory=dict)
    critical_target_category_statuses: Mapping[str, SafetyStatus | str] = field(default_factory=dict)
    critical_target_criticalities: tuple[Criticality | str, ...] = (Criticality.CRITICAL,)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "high_downtime_cost_threshold",
            _validate_optional_non_negative_number(
                self.high_downtime_cost_threshold,
                label="high_downtime_cost_threshold",
            ),
        )
        object.__setattr__(
            self,
            "high_evidence_loss_risk_threshold",
            _validate_optional_probability(
                self.high_evidence_loss_risk_threshold,
                label="high_evidence_loss_risk_threshold",
            ),
        )
        object.__setattr__(
            self,
            "critical_target_action_statuses",
            MappingProxyType(_normalize_status_mapping(self.critical_target_action_statuses)),
        )
        object.__setattr__(
            self,
            "critical_target_category_statuses",
            MappingProxyType(_normalize_status_mapping(self.critical_target_category_statuses)),
        )
        try:
            criticalities = tuple(Criticality(value) for value in self.critical_target_criticalities)
        except ValueError as exc:
            raise InvalidSafetyConfigError("critical_target_criticalities contains an unknown value.") from exc
        object.__setattr__(self, "critical_target_criticalities", criticalities)


@dataclass(frozen=True, slots=True)
class SafetyReason:
    """A traceable reason emitted by an explicit safety rule."""

    rule_id: str
    status: SafetyStatus
    message: str
    source: str
    sort_key: tuple[Any, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", SafetyStatus(self.status))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class PrimitiveSafetyEvaluation:
    """Safety decision for one defender primitive candidate."""

    candidate_id: str
    action_id: str
    target_id: str
    status: SafetyStatus
    reasons: tuple[str, ...]
    reason_details: tuple[SafetyReason, ...] = ()

    @property
    def requires_approval(self) -> bool:
        return self.status is SafetyStatus.REQUIRES_APPROVAL

    @property
    def blocked(self) -> bool:
        return self.status is SafetyStatus.BLOCKED


@dataclass(frozen=True, slots=True)
class BundleSafetyEvaluation:
    """Safety decision for a defender action bundle candidate."""

    bundle_id: str
    status: SafetyStatus
    reasons: tuple[str, ...]
    primitive_evaluations: tuple[PrimitiveSafetyEvaluation, ...]
    reason_details: tuple[SafetyReason, ...] = ()

    @property
    def requires_approval(self) -> bool:
        return self.status is SafetyStatus.REQUIRES_APPROVAL

    @property
    def blocked(self) -> bool:
        return self.status is SafetyStatus.BLOCKED


def status_rank(status: SafetyStatus | str) -> int:
    return _STATUS_RANK[SafetyStatus(status)]


def strictest_status(statuses: tuple[SafetyStatus, ...] | list[SafetyStatus]) -> SafetyStatus:
    if not statuses:
        return SafetyStatus.ALLOWED_AUTO
    return max((SafetyStatus(status) for status in statuses), key=status_rank)


def ordered_reasons(reasons: tuple[SafetyReason, ...] | list[SafetyReason]) -> tuple[SafetyReason, ...]:
    return tuple(sorted(reasons, key=lambda reason: reason.sort_key))


def reason_messages(reasons: tuple[SafetyReason, ...] | list[SafetyReason]) -> tuple[str, ...]:
    return tuple(reason.message for reason in ordered_reasons(reasons))


def _normalize_status_mapping(raw_mapping: Mapping[str, SafetyStatus | str]) -> dict[str, SafetyStatus]:
    normalized: dict[str, SafetyStatus] = {}
    for key, value in raw_mapping.items():
        if not isinstance(key, str) or not key:
            raise InvalidSafetyConfigError("critical target status mapping keys must be non-empty strings.")
        normalized[key] = SafetyStatus(value)
    return normalized


def _validate_optional_non_negative_number(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidSafetyConfigError(f"{label} must be numeric when provided.")
    number = float(value)
    if not isfinite(number):
        raise InvalidSafetyConfigError(f"{label} must be finite.")
    if number < 0.0:
        raise InvalidSafetyConfigError(f"{label} must be non-negative.")
    return number


def _validate_optional_probability(value: Any, *, label: str) -> float | None:
    probability = _validate_optional_non_negative_number(value, label=label)
    if probability is not None and probability > 1.0:
        raise InvalidSafetyConfigError(f"{label} must be within [0, 1].")
    return probability
