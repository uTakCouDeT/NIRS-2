"""Validation helpers for belief probability distributions."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any

from vkr_decision_support.domain import AccessLevelDistribution, BeliefState
from vkr_decision_support.belief.errors import (
    InvalidDistributionError,
    InvalidProbabilityError,
    MissingAccessBeliefError,
)

ACCESS_DISTRIBUTION_TOLERANCE = 1e-6

_ACCESS_FIELDS = ("no_access", "user", "privileged", "persistent")


def validate_probability(value: Any, *, label: str = "probability") -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidProbabilityError(f"{label} must be numeric.")

    probability = float(value)
    if not isfinite(probability):
        raise InvalidProbabilityError(f"{label} must be finite.")
    if not 0.0 <= probability <= 1.0:
        raise InvalidProbabilityError(f"{label} must be within [0, 1].")
    return probability


def validate_access_distribution(
    distribution: AccessLevelDistribution | Mapping[str, Any],
    *,
    tolerance: float = ACCESS_DISTRIBUTION_TOLERANCE,
) -> AccessLevelDistribution:
    if isinstance(distribution, AccessLevelDistribution):
        raw = distribution.model_dump(mode="python")
    else:
        raw = dict(distribution)

    missing = [field for field in _ACCESS_FIELDS if field not in raw]
    if missing:
        raise InvalidDistributionError(f"Access distribution is missing fields: {missing}.")

    values = {
        field: validate_probability(raw[field], label=f"access distribution field '{field}'")
        for field in _ACCESS_FIELDS
    }
    total = sum(values.values())
    if abs(total - 1.0) > tolerance:
        raise InvalidDistributionError(
            f"Access distribution probabilities must sum to 1.0; got {total}."
        )

    return AccessLevelDistribution.model_validate(values)


def validate_access_belief(
    belief: BeliefState,
    node_id: str,
    *,
    tolerance: float = ACCESS_DISTRIBUTION_TOLERANCE,
) -> AccessLevelDistribution:
    distribution = belief.access_belief.get(node_id)
    if distribution is None:
        raise MissingAccessBeliefError(f"Missing access belief for node '{node_id}'.")
    return validate_access_distribution(distribution, tolerance=tolerance)
