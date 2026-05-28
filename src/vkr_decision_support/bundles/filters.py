"""Filtering helpers for primitive action bundle candidates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from typing import Any

from vkr_decision_support.bundles.model import SkippedBundle
from vkr_decision_support.candidates import AttackerActionCandidate, DefenderActionCandidate

PrimitiveCandidate = DefenderActionCandidate | AttackerActionCandidate

_COST_KEYS = ("total_cost", "resource_cost", "attack_cost", "cost")


def candidate_cost(candidate: PrimitiveCandidate) -> tuple[float, bool]:
    for key in _COST_KEYS:
        value = candidate.metadata.get(key)
        if _is_non_negative_number(value):
            return float(value), True

    costs = candidate.metadata.get("costs")
    if isinstance(costs, Mapping):
        for key in _COST_KEYS:
            value = costs.get(key)
            if _is_non_negative_number(value):
                return float(value), True

    return 0.0, False


def bundle_total_cost(candidates: Sequence[PrimitiveCandidate]) -> tuple[float, bool]:
    total = 0.0
    any_available = False
    for candidate in candidates:
        cost, available = candidate_cost(candidate)
        total += cost
        any_available = any_available or available
    return total, any_available


def bundle_skip_reason(
    candidates: Sequence[PrimitiveCandidate],
    *,
    max_total_cost: float | None,
) -> SkippedBundle | None:
    duplicate_reason = _duplicate_skip_reason(candidates)
    if duplicate_reason is not None:
        return duplicate_reason

    conflict_reason = _metadata_conflict_skip_reason(candidates)
    if conflict_reason is not None:
        return conflict_reason

    total_cost, cost_available = bundle_total_cost(candidates)
    if max_total_cost is not None and cost_available and total_cost > max_total_cost:
        return SkippedBundle(
            candidate_ids=tuple(candidate.candidate_id for candidate in candidates),
            reason="bundle total cost exceeds configured budget",
            metadata={"total_cost": total_cost, "max_total_cost": max_total_cost},
        )

    return None


def _duplicate_skip_reason(candidates: Sequence[PrimitiveCandidate]) -> SkippedBundle | None:
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        return SkippedBundle(
            candidate_ids=tuple(candidate_ids),
            reason="duplicate primitive candidate in bundle",
        )

    action_ids = [candidate.action_id for candidate in candidates]
    if len(action_ids) != len(set(action_ids)):
        return SkippedBundle(
            candidate_ids=tuple(candidate_ids),
            reason="duplicate action in bundle",
        )

    action_target_pairs = [(candidate.action_id, candidate.target_id) for candidate in candidates]
    if len(action_target_pairs) != len(set(action_target_pairs)):
        return SkippedBundle(
            candidate_ids=tuple(candidate_ids),
            reason="duplicate action-target pair in bundle",
        )

    return None


def _metadata_conflict_skip_reason(candidates: Sequence[PrimitiveCandidate]) -> SkippedBundle | None:
    action_ids = {candidate.action_id for candidate in candidates}
    categories = {
        category
        for category in (_candidate_category(candidate) for candidate in candidates)
        if category is not None
    }

    for candidate in candidates:
        other_action_ids = action_ids - {candidate.action_id}
        incompatible_action_ids = _string_set_from_metadata(
            candidate.metadata,
            ("incompatible_action_ids", "conflicts_with_action_ids"),
        )
        if incompatible_action_ids.intersection(other_action_ids):
            return SkippedBundle(
                candidate_ids=tuple(item.candidate_id for item in candidates),
                reason="bundle contains metadata-declared incompatible action ids",
                metadata={"candidate_id": candidate.candidate_id},
            )

        candidate_category = _candidate_category(candidate)
        other_categories = categories - ({candidate_category} if candidate_category else set())
        incompatible_categories = _string_set_from_metadata(
            candidate.metadata,
            ("incompatible_categories", "conflicts_with_categories"),
        )
        if incompatible_categories.intersection(other_categories):
            return SkippedBundle(
                candidate_ids=tuple(item.candidate_id for item in candidates),
                reason="bundle contains metadata-declared incompatible categories",
                metadata={"candidate_id": candidate.candidate_id},
            )

    return None


def _candidate_category(candidate: PrimitiveCandidate) -> str | None:
    value = candidate.metadata.get("action_category", candidate.metadata.get("category"))
    if isinstance(value, str) and value:
        return value
    return None


def _string_set_from_metadata(metadata: Mapping[str, Any], keys: Iterable[str]) -> set[str]:
    values: set[str] = set()
    for key in keys:
        raw_value = metadata.get(key)
        if isinstance(raw_value, str):
            values.add(raw_value)
        elif isinstance(raw_value, Iterable):
            values.update(item for item in raw_value if isinstance(item, str))
    return values


def _is_non_negative_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, Real) and float(value) >= 0.0
