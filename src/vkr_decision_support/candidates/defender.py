"""Primitive defender candidate generation."""

from __future__ import annotations

from vkr_decision_support.actions import ActionCatalog
from vkr_decision_support.candidates.filters import evaluate_belief_threshold, evaluate_preconditions
from vkr_decision_support.candidates.model import (
    CandidateApplicabilityStatus,
    DefenderActionCandidate,
    DefenderCandidateGenerationConfig,
)
from vkr_decision_support.domain import Actor, BeliefState
from vkr_decision_support.graph import IncidentGraph


def generate_defender_candidates(
    graph: IncidentGraph,
    belief: BeliefState,
    catalog: ActionCatalog,
    config: DefenderCandidateGenerationConfig | None = None,
) -> list[DefenderActionCandidate]:
    """Generate primitive defender action-target candidates.

    The generator only pairs configured defender actions with existing graph
    nodes of the declared target type. It does not build bundles, score actions,
    evaluate safety policy, or apply transition/observation effects.
    """

    candidate_config = config or DefenderCandidateGenerationConfig()
    candidates: list[DefenderActionCandidate] = []

    for action in catalog.defender_actions():
        if action.actor is not Actor.DEFENDER:
            continue

        for target in graph.nodes_by_type(action.target_type):
            reasons = [
                "target type matches action target type",
                "target is present in incident graph",
            ]
            metadata = {
                "action_name": action.name,
                "action_category": action.parameters.get("category"),
                "target_display_name": target.display_name,
                "resource_cost": action.costs.resource_cost,
                "operational_cost": action.costs.operational_cost,
                "downtime_cost": action.costs.downtime_cost,
                "evidence_loss_risk": action.costs.evidence_loss_risk,
                "total_cost": action.total_cost,
            }

            precondition_evaluation = evaluate_preconditions(
                action,
                target,
                graph,
                belief,
                candidate_config,
            )
            reasons.extend(precondition_evaluation.reasons)
            metadata.update(precondition_evaluation.metadata)

            if precondition_evaluation.status is CandidateApplicabilityStatus.APPLICABLE:
                belief_evaluation = evaluate_belief_threshold(action, target, belief, candidate_config)
                status = belief_evaluation.status
                reasons.extend(belief_evaluation.reasons)
                metadata.update(belief_evaluation.metadata)
            else:
                status = precondition_evaluation.status

            candidates.append(
                DefenderActionCandidate(
                    candidate_id=_candidate_id(action.id, target.id),
                    action_id=action.id,
                    target_id=target.id,
                    target_type=target.type,
                    applicability_status=status,
                    reasons=tuple(reasons),
                    metadata=metadata,
                )
            )

    return candidates


def _candidate_id(action_id: str, target_id: str) -> str:
    return f"{action_id}:{target_id}"
