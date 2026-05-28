"""Typed result models for the one-step expected loss solver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

from vkr_decision_support.bundles import AttackerActionBundleCandidate, DefenderActionBundleCandidate
from vkr_decision_support.domain import SafetyStatus
from vkr_decision_support.evaluation import (
    AttackerResponseResult,
    AttackerUtilityEstimate,
    DefenderLossEstimate,
    UnsupportedComponent,
)
from vkr_decision_support.game import TransitionEvaluationResult
from vkr_decision_support.safety import BundleSafetyEvaluation
from vkr_decision_support.solver.errors import InvalidOneStepSolverConfigError


class BlockedBundleMode(str, Enum):
    """How the solver handles defender bundles blocked by safety policy."""

    EXCLUDE = "exclude"
    EVALUATE = "evaluate"


@dataclass(frozen=True, slots=True)
class OneStepSolverConfig:
    """Configuration for deterministic H=1 defender bundle evaluation."""

    blocked_bundle_mode: BlockedBundleMode | str = BlockedBundleMode.EXCLUDE
    rank_blocked_bundles: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocked_bundle_mode", BlockedBundleMode(self.blocked_bundle_mode))
        if not isinstance(self.rank_blocked_bundles, bool):
            raise InvalidOneStepSolverConfigError("rank_blocked_bundles must be a boolean.")
        if self.rank_blocked_bundles and self.blocked_bundle_mode is BlockedBundleMode.EXCLUDE:
            raise InvalidOneStepSolverConfigError(
                "rank_blocked_bundles requires blocked_bundle_mode='evaluate'."
            )


@dataclass(frozen=True, slots=True)
class AttackerOutcomeEvaluation:
    """Evaluation of one attacker bundle against one defender bundle."""

    attacker_bundle_id: str
    attacker_bundle: AttackerActionBundleCandidate
    transition_result: TransitionEvaluationResult
    attacker_utility: AttackerUtilityEstimate
    defender_loss: DefenderLossEstimate
    attacker_utility_value: float
    defender_loss_value: float
    response_probability: float
    attacker_success_proxy: float
    unsupported_components: tuple[UnsupportedComponent, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "attacker_utility_value",
            _validate_finite_number(self.attacker_utility_value, label="attacker_utility_value"),
        )
        object.__setattr__(
            self,
            "defender_loss_value",
            _validate_finite_number(self.defender_loss_value, label="defender_loss_value"),
        )
        object.__setattr__(
            self,
            "response_probability",
            _validate_probability(self.response_probability, label="response_probability"),
        )
        object.__setattr__(
            self,
            "attacker_success_proxy",
            _validate_probability(self.attacker_success_proxy, label="attacker_success_proxy"),
        )
        object.__setattr__(self, "unsupported_components", tuple(self.unsupported_components))
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True, slots=True)
class DefenderBundleEvaluation:
    """Aggregated one-step evaluation for one defender bundle."""

    rank: int | None
    bundle_id: str
    defender_bundle: DefenderActionBundleCandidate
    safety_evaluation: BundleSafetyEvaluation
    safety_status: SafetyStatus
    blocked: bool
    excluded_by_solver: bool
    exclusion_reason: str | None
    per_attacker_outcomes: tuple[AttackerOutcomeEvaluation, ...]
    attacker_response_probabilities: Mapping[str, float]
    attacker_response_result: AttackerResponseResult | None
    expected_loss: float | None
    worst_case_loss: float | None
    best_case_loss: float | None
    attacker_success_proxy: float | None
    expected_response_cost: float | None
    unsupported_components: tuple[UnsupportedComponent, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "safety_status", SafetyStatus(self.safety_status))
        object.__setattr__(self, "per_attacker_outcomes", tuple(self.per_attacker_outcomes))
        object.__setattr__(
            self,
            "attacker_response_probabilities",
            MappingProxyType(dict(self.attacker_response_probabilities)),
        )
        for field_name in (
            "expected_loss",
            "worst_case_loss",
            "best_case_loss",
            "attacker_success_proxy",
            "expected_response_cost",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _validate_finite_number(value, label=field_name),
                )
        object.__setattr__(self, "unsupported_components", tuple(self.unsupported_components))
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True, slots=True)
class OneStepSolverResult:
    """Ranked one-step defender bundle evaluations."""

    ranked_defender_bundles: tuple[DefenderBundleEvaluation, ...]
    best_bundle_id: str | None
    warnings: tuple[str, ...] = ()
    unsupported_components: tuple[UnsupportedComponent, ...] = ()
    notes: tuple[str, ...] = field(
        default=(
            "one-step solver is deterministic and side-effect free",
            "one-step solver evaluates H=1 only",
            "one-step solver does not generate actions, bundles, observations, or belief updates",
        )
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "ranked_defender_bundles", tuple(self.ranked_defender_bundles))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "unsupported_components", tuple(self.unsupported_components))
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def evaluated_bundle_count(self) -> int:
        return sum(not evaluation.excluded_by_solver for evaluation in self.ranked_defender_bundles)

    @property
    def excluded_bundle_ids(self) -> tuple[str, ...]:
        return tuple(
            evaluation.bundle_id
            for evaluation in self.ranked_defender_bundles
            if evaluation.excluded_by_solver
        )


def _validate_probability(value: Any, *, label: str) -> float:
    number = _validate_finite_number(value, label=label)
    if not 0.0 <= number <= 1.0:
        raise InvalidOneStepSolverConfigError(f"{label} must be within [0, 1].")
    return number


def _validate_finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidOneStepSolverConfigError(f"{label} must be numeric.")
    number = float(value)
    if not isfinite(number):
        raise InvalidOneStepSolverConfigError(f"{label} must be finite.")
    return number
