"""Models for primitive action candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Any

from vkr_decision_support.candidates.errors import InvalidCandidateGenerationConfigError
from vkr_decision_support.domain import NodeType


class CandidateApplicabilityStatus(str, Enum):
    """Applicability state for a generated primitive candidate."""

    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    SKIPPED_UNSUPPORTED_CONDITION = "skipped_unsupported_condition"


@dataclass(frozen=True, slots=True)
class DefenderActionCandidate:
    """Concrete defender action paired with a graph target."""

    candidate_id: str
    action_id: str
    target_id: str
    target_type: NodeType
    applicability_status: CandidateApplicabilityStatus
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AttackerActionCandidate:
    """Concrete attacker action paired with a graph target."""

    candidate_id: str
    action_id: str
    target_id: str
    target_type: NodeType
    applicability_status: CandidateApplicabilityStatus
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DefenderCandidateGenerationConfig:
    """Small configuration for belief-aware candidate filtering."""

    min_compromise_probability: float = 0.2
    min_ioc_malicious_probability: float = 0.5
    belief_optional_categories: tuple[str, ...] = (
        "investigative",
        "investigation",
        "forensic",
        "forensics",
        "monitoring",
    )

    def __post_init__(self) -> None:
        _validate_probability(
            self.min_compromise_probability,
            label="min_compromise_probability",
        )
        _validate_probability(
            self.min_ioc_malicious_probability,
            label="min_ioc_malicious_probability",
        )


@dataclass(frozen=True, slots=True)
class AttackerCandidateGenerationConfig:
    """Small configuration for structural attacker candidate filtering."""

    min_compromise_probability: float = 0.0
    min_source_compromise_probability: float = 0.0
    min_ioc_malicious_probability: float = 0.5
    min_edge_usage_probability: float = 0.2

    def __post_init__(self) -> None:
        _validate_probability(
            self.min_compromise_probability,
            label="min_compromise_probability",
        )
        _validate_probability(
            self.min_source_compromise_probability,
            label="min_source_compromise_probability",
        )
        _validate_probability(
            self.min_ioc_malicious_probability,
            label="min_ioc_malicious_probability",
        )
        _validate_probability(
            self.min_edge_usage_probability,
            label="min_edge_usage_probability",
        )


def _validate_probability(value: Any, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidCandidateGenerationConfigError(f"{label} must be numeric.")
    probability = float(value)
    if not isfinite(probability):
        raise InvalidCandidateGenerationConfigError(f"{label} must be finite.")
    if not 0.0 <= probability <= 1.0:
        raise InvalidCandidateGenerationConfigError(f"{label} must be within [0, 1].")
