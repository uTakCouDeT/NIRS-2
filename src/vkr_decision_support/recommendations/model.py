"""Typed models for MVP recommendation assembly."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

from vkr_decision_support.bundles import DefenderActionBundleCandidate
from vkr_decision_support.domain import SafetyStatus
from vkr_decision_support.recommendations.errors import InvalidRecommendationAssemblyConfigError


class RecommendationProfile(str, Enum):
    """Minimal explicit recommendation ordering profiles."""

    BALANCED = "balanced"
    CONSERVATIVE = "conservative"
    BUSINESS_CONTINUITY_FIRST = "business_continuity_first"
    FORENSICS_FIRST = "forensics_first"


@dataclass(frozen=True, slots=True)
class RecommendationAssemblyConfig:
    """Configuration for converting solver output to analyst-facing records."""

    profile: RecommendationProfile | str = RecommendationProfile.BALANCED
    preserve_solver_order: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", RecommendationProfile(self.profile))
        if not isinstance(self.preserve_solver_order, bool):
            raise InvalidRecommendationAssemblyConfigError("preserve_solver_order must be a boolean.")


@dataclass(frozen=True, slots=True)
class RecommendationOption:
    """One selected, alternative, blocked, or excluded defender option."""

    bundle_id: str
    rank: int | None
    solver_rank: int | None
    defender_bundle: DefenderActionBundleCandidate
    expected_loss: float | None
    worst_case_loss: float | None
    regret: float | None
    regret_unavailable_reason: str | None
    safety_status: SafetyStatus
    requires_approval: bool
    blocked: bool
    excluded: bool
    exclusion_reason: str | None
    key_metrics: Mapping[str, float]
    reason_codes: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "safety_status", SafetyStatus(self.safety_status))
        object.__setattr__(self, "expected_loss", _validate_optional_number(self.expected_loss, "expected_loss"))
        object.__setattr__(self, "worst_case_loss", _validate_optional_number(self.worst_case_loss, "worst_case_loss"))
        object.__setattr__(self, "regret", _validate_optional_number(self.regret, "regret"))
        object.__setattr__(self, "key_metrics", MappingProxyType(dict(self.key_metrics)))
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True, slots=True)
class RecommendationAssemblyResult:
    """Structured MVP recommendation output from a one-step solver result."""

    selected: RecommendationOption | None
    selected_bundle_id: str | None
    ranked_alternatives: tuple[RecommendationOption, ...]
    blocked_options: tuple[RecommendationOption, ...]
    excluded_options: tuple[RecommendationOption, ...]
    all_options: tuple[RecommendationOption, ...]
    profile: RecommendationProfile
    reason_codes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    unsupported_reason_codes: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(
        default=(
            "recommendation assembly is deterministic and side-effect free",
            "recommendation assembly consumes one-step solver output and does not solve",
            "recommendation assembly does not generate natural language explanations",
        )
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", RecommendationProfile(self.profile))
        object.__setattr__(self, "ranked_alternatives", tuple(self.ranked_alternatives))
        object.__setattr__(self, "blocked_options", tuple(self.blocked_options))
        object.__setattr__(self, "excluded_options", tuple(self.excluded_options))
        object.__setattr__(self, "all_options", tuple(self.all_options))
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "unsupported_reason_codes", tuple(self.unsupported_reason_codes))
        object.__setattr__(self, "notes", tuple(self.notes))


def _validate_optional_number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidRecommendationAssemblyConfigError(f"{label} must be numeric when provided.")
    number = float(value)
    if not isfinite(number):
        raise InvalidRecommendationAssemblyConfigError(f"{label} must be finite.")
    return number
