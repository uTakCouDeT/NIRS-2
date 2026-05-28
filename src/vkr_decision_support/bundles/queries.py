"""Read-only helpers for generated bundle candidates."""

from __future__ import annotations

from collections.abc import Iterable

from vkr_decision_support.bundles.model import ActionBundleCandidate
from vkr_decision_support.domain import Actor


def applicable_bundles(
    bundles: Iterable[ActionBundleCandidate],
) -> tuple[ActionBundleCandidate, ...]:
    return tuple(bundles)


def filter_bundles_by_actor(
    bundles: Iterable[ActionBundleCandidate],
    actor: Actor | str,
) -> tuple[ActionBundleCandidate, ...]:
    actor_value = Actor(actor)
    return tuple(bundle for bundle in bundles if bundle.actor is actor_value)


def filter_bundles_by_target(
    bundles: Iterable[ActionBundleCandidate],
    target_id: str,
) -> tuple[ActionBundleCandidate, ...]:
    return tuple(bundle for bundle in bundles if target_id in bundle.target_ids)


def sort_bundles_by_total_cost(
    bundles: Iterable[ActionBundleCandidate],
) -> tuple[ActionBundleCandidate, ...]:
    return tuple(sorted(bundles, key=lambda bundle: (bundle.total_cost, bundle.bundle_id)))
