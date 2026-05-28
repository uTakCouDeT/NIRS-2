"""Typed models for defender loss and attacker utility evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

from vkr_decision_support.domain import AccessLevel
from vkr_decision_support.evaluation.errors import InvalidEvaluationConfigError


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Explicit deterministic defaults for loss and utility components."""

    requested_loss_components: tuple[str, ...] = (
        "attack_damage",
        "response_cost",
        "downtime_cost",
        "evidence_loss",
    )
    requested_utility_components: tuple[str, ...] = (
        "gained_access_value",
        "progress_to_goal",
        "attack_cost",
        "detection_risk",
        "blocked_penalty",
    )
    access_damage_factors: Mapping[AccessLevel | int, float] = field(
        default_factory=lambda: MappingProxyType(
            {
                AccessLevel.NO_ACCESS: 0.0,
                AccessLevel.USER: 0.3,
                AccessLevel.PRIVILEGED: 0.7,
                AccessLevel.PERSISTENT: 1.0,
            }
        )
    )
    default_evidence_importance: float = 1.0
    default_blocked_penalty: float = 0.0
    default_progress_to_goal: float | None = None
    uncertainty_penalty_weight: float = 0.0
    terminal_penalty_weight: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "requested_loss_components", tuple(self.requested_loss_components))
        object.__setattr__(self, "requested_utility_components", tuple(self.requested_utility_components))
        object.__setattr__(
            self,
            "access_damage_factors",
            MappingProxyType(_normalize_access_factors(self.access_damage_factors)),
        )
        object.__setattr__(
            self,
            "default_evidence_importance",
            _validate_non_negative_number(
                self.default_evidence_importance,
                label="default_evidence_importance",
            ),
        )
        object.__setattr__(
            self,
            "default_blocked_penalty",
            _validate_non_negative_number(
                self.default_blocked_penalty,
                label="default_blocked_penalty",
            ),
        )
        if self.default_progress_to_goal is not None:
            object.__setattr__(
                self,
                "default_progress_to_goal",
                _validate_non_negative_number(
                    self.default_progress_to_goal,
                    label="default_progress_to_goal",
                ),
            )
        object.__setattr__(
            self,
            "uncertainty_penalty_weight",
            _validate_non_negative_number(
                self.uncertainty_penalty_weight,
                label="uncertainty_penalty_weight",
            ),
        )
        object.__setattr__(
            self,
            "terminal_penalty_weight",
            _validate_non_negative_number(
                self.terminal_penalty_weight,
                label="terminal_penalty_weight",
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationComponent:
    """One supported loss or utility component contribution."""

    name: str
    value: float
    weighted_value: float
    reason: str
    references: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _validate_finite_number(self.value, label=f"{self.name}.value"))
        object.__setattr__(
            self,
            "weighted_value",
            _validate_finite_number(self.weighted_value, label=f"{self.name}.weighted_value"),
        )
        object.__setattr__(self, "references", tuple(self.references))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class UnsupportedComponent:
    """A requested component or upstream effect that the evaluator cannot interpret."""

    evaluator: str
    component: str
    reason: str
    references: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "references", tuple(self.references))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class DefenderLossEstimate:
    """Deterministic defender loss estimate for one defender/attacker bundle pair."""

    defender_bundle_id: str
    attacker_bundle_id: str
    total_loss: float
    components: tuple[EvaluationComponent, ...]
    unsupported_components: tuple[UnsupportedComponent, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "total_loss", _validate_finite_number(self.total_loss, label="total_loss"))
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "unsupported_components", tuple(self.unsupported_components))
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def component_values(self) -> Mapping[str, float]:
        return MappingProxyType({component.name: component.weighted_value for component in self.components})


@dataclass(frozen=True, slots=True)
class AttackerUtilityEstimate:
    """Deterministic attacker utility estimate for one attacker bundle."""

    defender_bundle_id: str
    attacker_bundle_id: str
    total_utility: float
    components: tuple[EvaluationComponent, ...]
    unsupported_components: tuple[UnsupportedComponent, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "total_utility", _validate_finite_number(self.total_utility, label="total_utility"))
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "unsupported_components", tuple(self.unsupported_components))
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def component_values(self) -> Mapping[str, float]:
        return MappingProxyType({component.name: component.weighted_value for component in self.components})


def _normalize_access_factors(raw: Mapping[AccessLevel | int, float]) -> dict[AccessLevel, float]:
    normalized: dict[AccessLevel, float] = {}
    for key, value in raw.items():
        try:
            access_level = AccessLevel(key)
        except ValueError as exc:
            raise InvalidEvaluationConfigError(f"Unknown access level '{key}'.") from exc
        normalized[access_level] = _validate_non_negative_number(
            value,
            label=f"access_damage_factors[{access_level.value}]",
        )
    return normalized


def _validate_non_negative_number(value: Any, *, label: str) -> float:
    number = _validate_finite_number(value, label=label)
    if number < 0.0:
        raise InvalidEvaluationConfigError(f"{label} must be non-negative.")
    return number


def _validate_finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidEvaluationConfigError(f"{label} must be numeric.")
    number = float(value)
    if not isfinite(number):
        raise InvalidEvaluationConfigError(f"{label} must be finite.")
    return number
