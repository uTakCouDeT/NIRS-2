"""Models for generated primitive action bundle candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from typing import Any

from vkr_decision_support.bundles.errors import InvalidBundleGenerationConfigError
from vkr_decision_support.domain import Actor


@dataclass(frozen=True, slots=True)
class ActionBundleCandidate:
    """Structured bundle of already generated primitive action candidates."""

    bundle_id: str
    actor: Actor
    candidate_ids: tuple[str, ...]
    action_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    size: int
    total_cost: float
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DefenderActionBundleCandidate(ActionBundleCandidate):
    """Defender action bundle candidate."""


@dataclass(frozen=True, slots=True)
class AttackerActionBundleCandidate(ActionBundleCandidate):
    """Attacker action bundle candidate."""


@dataclass(frozen=True, slots=True)
class SkippedBundle:
    """Rejected primitive or bundle combination with a short reason."""

    candidate_ids: tuple[str, ...]
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BundleGenerationResult:
    """Bundle generation output plus skipped combination trace."""

    actor: Actor
    bundles: tuple[ActionBundleCandidate, ...]
    skipped: tuple[SkippedBundle, ...] = ()

    @property
    def bundle_count(self) -> int:
        return len(self.bundles)

    @property
    def skipped_count(self) -> int:
        return len(self.skipped)


@dataclass(frozen=True, slots=True)
class BundleGenerationConfig:
    """Small configuration for deterministic bundle construction."""

    max_defender_bundle_size: int = 3
    max_attacker_bundle_size: int = 1
    max_defender_total_cost: float | None = None
    max_attacker_total_cost: float | None = None
    max_bundles: int | None = None

    def __post_init__(self) -> None:
        _validate_positive_int(self.max_defender_bundle_size, label="max_defender_bundle_size")
        _validate_positive_int(self.max_attacker_bundle_size, label="max_attacker_bundle_size")
        _validate_optional_non_negative(self.max_defender_total_cost, label="max_defender_total_cost")
        _validate_optional_non_negative(self.max_attacker_total_cost, label="max_attacker_total_cost")
        if self.max_bundles is not None:
            _validate_positive_int(self.max_bundles, label="max_bundles")


def _validate_positive_int(value: Any, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidBundleGenerationConfigError(f"{label} must be an integer.")
    if value < 1:
        raise InvalidBundleGenerationConfigError(f"{label} must be at least 1.")


def _validate_optional_non_negative(value: Any, *, label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidBundleGenerationConfigError(f"{label} must be numeric when provided.")
    numeric = float(value)
    if not isfinite(numeric):
        raise InvalidBundleGenerationConfigError(f"{label} must be finite.")
    if numeric < 0.0:
        raise InvalidBundleGenerationConfigError(f"{label} must be non-negative.")
