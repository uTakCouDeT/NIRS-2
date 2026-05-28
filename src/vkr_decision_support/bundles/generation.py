"""Deterministic bundle construction from primitive candidates."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import TypeVar

from vkr_decision_support.bundles.filters import PrimitiveCandidate, bundle_skip_reason, bundle_total_cost
from vkr_decision_support.bundles.model import (
    ActionBundleCandidate,
    AttackerActionBundleCandidate,
    BundleGenerationConfig,
    BundleGenerationResult,
    DefenderActionBundleCandidate,
    SkippedBundle,
)
from vkr_decision_support.candidates import (
    AttackerActionCandidate,
    CandidateApplicabilityStatus,
    DefenderActionCandidate,
)
from vkr_decision_support.domain import Actor

BundleT = TypeVar("BundleT", bound=ActionBundleCandidate)


def generate_defender_bundles(
    candidates: Sequence[DefenderActionCandidate],
    config: BundleGenerationConfig | None = None,
) -> BundleGenerationResult:
    bundle_config = config or BundleGenerationConfig()
    return _generate_bundles(
        candidates,
        actor=Actor.DEFENDER,
        bundle_type=DefenderActionBundleCandidate,
        max_bundle_size=bundle_config.max_defender_bundle_size,
        max_total_cost=bundle_config.max_defender_total_cost,
        max_bundles=bundle_config.max_bundles,
    )


def generate_attacker_bundles(
    candidates: Sequence[AttackerActionCandidate],
    config: BundleGenerationConfig | None = None,
) -> BundleGenerationResult:
    bundle_config = config or BundleGenerationConfig()
    return _generate_bundles(
        candidates,
        actor=Actor.ATTACKER,
        bundle_type=AttackerActionBundleCandidate,
        max_bundle_size=bundle_config.max_attacker_bundle_size,
        max_total_cost=bundle_config.max_attacker_total_cost,
        max_bundles=bundle_config.max_bundles,
    )


def _generate_bundles(
    candidates: Sequence[PrimitiveCandidate],
    *,
    actor: Actor,
    bundle_type: type[BundleT],
    max_bundle_size: int,
    max_total_cost: float | None,
    max_bundles: int | None,
) -> BundleGenerationResult:
    applicable_candidates, skipped = _applicable_unique_candidates(candidates)
    bundles: list[ActionBundleCandidate] = []

    largest_size = min(max_bundle_size, len(applicable_candidates))
    for size in range(1, largest_size + 1):
        for candidate_group in combinations(applicable_candidates, size):
            skip_reason = bundle_skip_reason(candidate_group, max_total_cost=max_total_cost)
            if skip_reason is not None:
                skipped.append(skip_reason)
                continue

            bundles.append(_build_bundle(candidate_group, actor=actor, bundle_type=bundle_type))
            if max_bundles is not None and len(bundles) >= max_bundles:
                return BundleGenerationResult(actor=actor, bundles=tuple(bundles), skipped=tuple(skipped))

    return BundleGenerationResult(actor=actor, bundles=tuple(bundles), skipped=tuple(skipped))


def _applicable_unique_candidates(
    candidates: Sequence[PrimitiveCandidate],
) -> tuple[tuple[PrimitiveCandidate, ...], list[SkippedBundle]]:
    applicable: list[PrimitiveCandidate] = []
    skipped: list[SkippedBundle] = []
    seen_candidate_ids: set[str] = set()

    for candidate in sorted(candidates, key=lambda item: item.candidate_id):
        if candidate.applicability_status is not CandidateApplicabilityStatus.APPLICABLE:
            skipped.append(
                SkippedBundle(
                    candidate_ids=(candidate.candidate_id,),
                    reason="primitive candidate is not applicable",
                    metadata={"applicability_status": candidate.applicability_status.value},
                )
            )
            continue

        if candidate.candidate_id in seen_candidate_ids:
            skipped.append(
                SkippedBundle(
                    candidate_ids=(candidate.candidate_id,),
                    reason="duplicate primitive candidate skipped before bundling",
                )
            )
            continue

        seen_candidate_ids.add(candidate.candidate_id)
        applicable.append(candidate)

    return tuple(applicable), skipped


def _build_bundle(
    candidates: Sequence[PrimitiveCandidate],
    *,
    actor: Actor,
    bundle_type: type[BundleT],
) -> BundleT:
    candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
    action_ids = tuple(candidate.action_id for candidate in candidates)
    target_ids = tuple(candidate.target_id for candidate in candidates)
    total_cost, cost_available = bundle_total_cost(candidates)

    reasons = (
        "all primitive candidates are applicable",
        "bundle size within configured limit",
    )
    if cost_available:
        reasons = (*reasons, "bundle total cost computed from primitive candidate metadata")

    return bundle_type(
        bundle_id=_bundle_id(actor, candidate_ids),
        actor=actor,
        candidate_ids=candidate_ids,
        action_ids=action_ids,
        target_ids=target_ids,
        size=len(candidates),
        total_cost=total_cost,
        reasons=reasons,
        metadata={
            "candidate_reasons": {
                candidate.candidate_id: candidate.reasons for candidate in candidates
            },
            "candidate_metadata": {
                candidate.candidate_id: candidate.metadata for candidate in candidates
            },
            "cost_available": cost_available,
        },
    )


def _bundle_id(actor: Actor, candidate_ids: tuple[str, ...]) -> str:
    prefix = "D" if actor is Actor.DEFENDER else "A"
    return f"{prefix}:{'|'.join(candidate_ids)}"
