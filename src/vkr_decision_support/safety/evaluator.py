"""Safety evaluator for defender primitive candidates and bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from vkr_decision_support.actions import ActionCatalog
from vkr_decision_support.bundles import DefenderActionBundleCandidate
from vkr_decision_support.candidates import DefenderActionCandidate
from vkr_decision_support.domain import Actor, SafetyPolicy, SafetyStatus
from vkr_decision_support.graph import IncidentGraph
from vkr_decision_support.safety.errors import (
    MissingPrimitiveCandidateError,
    NonDefenderSafetyEvaluationError,
)
from vkr_decision_support.safety.model import (
    BundleSafetyEvaluation,
    PrimitiveSafetyEvaluation,
    SafetyEvaluationConfig,
    SafetyReason,
    ordered_reasons,
    reason_messages,
    strictest_status,
)
from vkr_decision_support.safety.rules import SafetyRuleContext, evaluate_primitive_rules


class SafetyEvaluator:
    """Evaluate safety separately from solver, loss or scoring logic."""

    def __init__(
        self,
        *,
        config: SafetyEvaluationConfig | None = None,
        policy: SafetyPolicy | None = None,
    ) -> None:
        self.config = config or SafetyEvaluationConfig()
        self.policy = policy

    def evaluate_candidate(
        self,
        candidate: DefenderActionCandidate,
        *,
        catalog: ActionCatalog,
        graph: IncidentGraph,
    ) -> PrimitiveSafetyEvaluation:
        action = catalog.get(candidate.action_id)
        if action.actor is not Actor.DEFENDER:
            raise NonDefenderSafetyEvaluationError(
                f"Safety evaluator expected defender action, got '{action.actor.value}'."
            )

        target = graph.get_node(candidate.target_id)
        context = SafetyRuleContext(
            candidate=candidate,
            action=action,
            target=target,
            graph=graph,
            config=self.config,
            policy=self.policy,
        )
        reasons = ordered_reasons(evaluate_primitive_rules(context))
        status = strictest_status([reason.status for reason in reasons])

        if not reasons:
            reasons = (
                SafetyReason(
                    rule_id="default.allowed_auto",
                    status=SafetyStatus.ALLOWED_AUTO,
                    message=(
                        f"No safety rule requires approval or blocks action '{candidate.action_id}' "
                        f"on target '{candidate.target_id}'."
                    ),
                    source="safety_default",
                    sort_key=(999, "default.allowed_auto", candidate.candidate_id),
                ),
            )
            status = SafetyStatus.ALLOWED_AUTO

        return PrimitiveSafetyEvaluation(
            candidate_id=candidate.candidate_id,
            action_id=candidate.action_id,
            target_id=candidate.target_id,
            status=status,
            reasons=reason_messages(reasons),
            reason_details=reasons,
        )

    def evaluate_candidates(
        self,
        candidates: Sequence[DefenderActionCandidate],
        *,
        catalog: ActionCatalog,
        graph: IncidentGraph,
    ) -> tuple[PrimitiveSafetyEvaluation, ...]:
        return tuple(
            self.evaluate_candidate(candidate, catalog=catalog, graph=graph)
            for candidate in sorted(candidates, key=lambda item: item.candidate_id)
        )

    def evaluate_bundle(
        self,
        bundle: DefenderActionBundleCandidate,
        *,
        candidates: Sequence[DefenderActionCandidate] | Mapping[str, DefenderActionCandidate],
        catalog: ActionCatalog,
        graph: IncidentGraph,
    ) -> BundleSafetyEvaluation:
        if bundle.actor is not Actor.DEFENDER:
            raise NonDefenderSafetyEvaluationError(
                f"Safety evaluator expected defender bundle, got '{bundle.actor.value}'."
            )

        candidate_by_id = _candidate_mapping(candidates)
        primitive_evaluations = []
        for candidate_id in bundle.candidate_ids:
            try:
                candidate = candidate_by_id[candidate_id]
            except KeyError as exc:
                raise MissingPrimitiveCandidateError(
                    f"Bundle '{bundle.bundle_id}' references missing primitive candidate '{candidate_id}'."
                ) from exc
            primitive_evaluations.append(
                self.evaluate_candidate(candidate, catalog=catalog, graph=graph)
            )

        return aggregate_bundle_safety(
            bundle_id=bundle.bundle_id,
            primitive_evaluations=tuple(primitive_evaluations),
        )


def evaluate_defender_candidate_safety(
    candidate: DefenderActionCandidate,
    *,
    catalog: ActionCatalog,
    graph: IncidentGraph,
    config: SafetyEvaluationConfig | None = None,
    policy: SafetyPolicy | None = None,
) -> PrimitiveSafetyEvaluation:
    evaluator = SafetyEvaluator(config=config, policy=policy)
    return evaluator.evaluate_candidate(candidate, catalog=catalog, graph=graph)


def evaluate_defender_bundle_safety(
    bundle: DefenderActionBundleCandidate,
    *,
    candidates: Sequence[DefenderActionCandidate] | Mapping[str, DefenderActionCandidate],
    catalog: ActionCatalog,
    graph: IncidentGraph,
    config: SafetyEvaluationConfig | None = None,
    policy: SafetyPolicy | None = None,
) -> BundleSafetyEvaluation:
    evaluator = SafetyEvaluator(config=config, policy=policy)
    return evaluator.evaluate_bundle(bundle, candidates=candidates, catalog=catalog, graph=graph)


def aggregate_bundle_safety(
    *,
    bundle_id: str,
    primitive_evaluations: Sequence[PrimitiveSafetyEvaluation],
) -> BundleSafetyEvaluation:
    statuses = [evaluation.status for evaluation in primitive_evaluations]
    status = strictest_status(statuses)

    reason_details: list[SafetyReason] = []
    for primitive_index, evaluation in enumerate(primitive_evaluations):
        for reason_index, detail in enumerate(evaluation.reason_details):
            reason_details.append(
                SafetyReason(
                    rule_id=f"{evaluation.candidate_id}.{detail.rule_id}",
                    status=detail.status,
                    message=(
                        f"Primitive '{evaluation.candidate_id}': {detail.message}"
                    ),
                    source=detail.source,
                    sort_key=(primitive_index, reason_index, detail.rule_id),
                    metadata=detail.metadata,
                )
            )

    reason_details.append(
        SafetyReason(
            rule_id="bundle.strictest_primitive_status",
            status=status,
            message=f"Bundle '{bundle_id}' safety status is {status.value} by strictest primitive status.",
            source="bundle_aggregation",
            sort_key=(999, "bundle.strictest_primitive_status", bundle_id),
        )
    )

    ordered_details = ordered_reasons(reason_details)
    return BundleSafetyEvaluation(
        bundle_id=bundle_id,
        status=status,
        reasons=reason_messages(ordered_details),
        primitive_evaluations=tuple(primitive_evaluations),
        reason_details=ordered_details,
    )


def _candidate_mapping(
    candidates: Sequence[DefenderActionCandidate] | Mapping[str, DefenderActionCandidate],
) -> Mapping[str, DefenderActionCandidate]:
    if isinstance(candidates, Mapping):
        return candidates
    return {candidate.candidate_id: candidate for candidate in candidates}
