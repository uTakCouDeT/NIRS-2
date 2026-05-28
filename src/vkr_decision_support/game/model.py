"""Typed models for one-step transition evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

from vkr_decision_support.domain import AccessLevel
from vkr_decision_support.game.errors import InvalidTransitionConfigError


@dataclass(frozen=True, slots=True)
class TransitionEvaluationConfig:
    """Explicit defaults for the thin deterministic transition evaluator."""

    default_success_probability: float = 0.0
    default_detection_probability: float = 0.0
    default_access_factor: float = 1.0
    access_factors: Mapping[AccessLevel | int, float] = field(
        default_factory=lambda: MappingProxyType(
            {
                AccessLevel.NO_ACCESS: 0.0,
                AccessLevel.USER: 1.0,
                AccessLevel.PRIVILEGED: 1.4,
                AccessLevel.PERSISTENT: 1.6,
            }
        )
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "default_success_probability",
            _validate_probability(
                self.default_success_probability,
                label="default_success_probability",
            ),
        )
        object.__setattr__(
            self,
            "default_detection_probability",
            _validate_probability(
                self.default_detection_probability,
                label="default_detection_probability",
            ),
        )
        object.__setattr__(
            self,
            "default_access_factor",
            _validate_non_negative_number(
                self.default_access_factor,
                label="default_access_factor",
            ),
        )
        object.__setattr__(
            self,
            "access_factors",
            MappingProxyType(_normalize_access_factors(self.access_factors)),
        )


@dataclass(frozen=True, slots=True)
class DefenderTransitionEffect:
    """Supported defender effect that can alter attacker transition estimates."""

    candidate_id: str
    action_id: str
    target_id: str
    effect_type: str
    affected_edge_ids: tuple[str, ...] = ()
    success_multiplier: float | None = None
    reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class UnsupportedTransitionEffect:
    """Transition-relevant effect that the MVP evaluator does not interpret."""

    actor: str
    candidate_id: str
    action_id: str
    effect_type: str
    reason: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))


@dataclass(frozen=True, slots=True)
class AttackerActionTransitionResult:
    """Estimated transition contribution of one attacker primitive candidate."""

    candidate_id: str
    action_id: str
    target_id: str
    source_node_id: str | None
    edge_id: str | None
    base_success_probability: float
    access_factor: float
    defender_success_multiplier: float
    success_probability_estimate: float
    detection_probability_estimate: float
    reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class PredictedCompromiseChange:
    """Non-mutating estimate of possible compromise probability change."""

    node_id: str
    current_compromise_probability: float
    success_probability_estimate: float
    delta_probability_estimate: float
    reason: str


@dataclass(frozen=True, slots=True)
class TransitionEvaluationResult:
    """One-step deterministic transition estimate for two already generated bundles."""

    defender_bundle_id: str
    attacker_bundle_id: str
    attacker_action_results: tuple[AttackerActionTransitionResult, ...]
    defender_effects: tuple[DefenderTransitionEffect, ...]
    success_probability_estimate: float
    detection_probability_estimate: float
    predicted_compromise_changes: tuple[PredictedCompromiseChange, ...]
    blocked_or_reduced_edges: tuple[str, ...]
    notes: tuple[str, ...]
    unsupported_effects: tuple[UnsupportedTransitionEffect, ...]


def clamp_probability(value: float) -> float:
    return min(1.0, max(0.0, value))


def _normalize_access_factors(raw: Mapping[AccessLevel | int, float]) -> dict[AccessLevel, float]:
    normalized: dict[AccessLevel, float] = {}
    for key, value in raw.items():
        try:
            access_level = AccessLevel(key)
        except ValueError as exc:
            raise InvalidTransitionConfigError(f"Unknown access level '{key}'.") from exc
        normalized[access_level] = _validate_non_negative_number(
            value,
            label=f"access_factors[{access_level.value}]",
        )
    return normalized


def _validate_probability(value: Any, *, label: str) -> float:
    number = _validate_non_negative_number(value, label=label)
    if number > 1.0:
        raise InvalidTransitionConfigError(f"{label} must be within [0, 1].")
    return number


def _validate_non_negative_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidTransitionConfigError(f"{label} must be numeric.")
    number = float(value)
    if not isfinite(number):
        raise InvalidTransitionConfigError(f"{label} must be finite.")
    if number < 0.0:
        raise InvalidTransitionConfigError(f"{label} must be non-negative.")
    return number
