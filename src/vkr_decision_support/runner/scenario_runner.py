"""Thin end-to-end runner for MVP scenario files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import (
    BundleGenerationResult,
    generate_attacker_bundles,
    generate_defender_bundles,
)
from vkr_decision_support.candidates import (
    AttackerActionCandidate,
    CandidateApplicabilityStatus,
    DefenderActionCandidate,
    generate_attacker_candidates,
    generate_defender_candidates,
)
from vkr_decision_support.domain import BeliefState, Scenario
from vkr_decision_support.explanation import build_explanation
from vkr_decision_support.graph import IncidentGraph, build_graph
from vkr_decision_support.recommendations import assemble_recommendations
from vkr_decision_support.runner.errors import ScenarioRunError
from vkr_decision_support.runner.model import ScenarioRunConfig, ScenarioRunResult
from vkr_decision_support.scenarios import load_scenario
from vkr_decision_support.solver import solve_one_step


def run_scenario(path: str | Path, config: ScenarioRunConfig | None = None) -> ScenarioRunResult:
    """Run the existing H=1 MVP decision-support flow for one scenario file."""

    run_config = config or ScenarioRunConfig()

    scenario = _run_stage("load_scenario", lambda: load_scenario(path))
    graph = _run_stage("build_graph", lambda: build_graph(scenario))
    belief = _run_stage("initialize_belief", lambda: initialize_belief(scenario))
    catalog = _run_stage("build_action_catalog", lambda: build_action_catalog(scenario))
    defender_candidates = _run_stage(
        "generate_defender_candidates",
        lambda: generate_defender_candidates(
            graph,
            belief,
            catalog,
            config=run_config.defender_candidate_config,
        ),
    )
    attacker_candidates = _run_stage(
        "generate_attacker_candidates",
        lambda: generate_attacker_candidates(
            graph,
            belief,
            catalog,
            config=run_config.attacker_candidate_config,
        ),
    )
    defender_bundle_result = _run_stage(
        "generate_defender_bundles",
        lambda: generate_defender_bundles(defender_candidates, config=run_config.bundle_config),
    )
    attacker_bundle_result = _run_stage(
        "generate_attacker_bundles",
        lambda: generate_attacker_bundles(attacker_candidates, config=run_config.bundle_config),
    )
    solver_result = _run_stage(
        "solve_one_step",
        lambda: solve_one_step(
            graph=graph,
            belief=belief,
            catalog=catalog,
            defender_bundles=defender_bundle_result.bundles,
            attacker_bundles=attacker_bundle_result.bundles,
            defender_candidates=defender_candidates,
            attacker_candidates=attacker_candidates,
            safety_config=run_config.safety_config,
            transition_config=run_config.transition_config,
            evaluation_config=run_config.evaluation_config,
            attacker_response_config=run_config.attacker_response_config,
            solver_config=run_config.solver_config,
        ),
    )
    recommendation_result = _run_stage(
        "assemble_recommendations",
        lambda: assemble_recommendations(solver_result, config=run_config.recommendation_config),
    )
    explanation_result = _run_stage(
        "build_explanation",
        lambda: build_explanation(
            recommendation=recommendation_result,
            solver_result=solver_result,
            graph=graph,
            belief=belief,
            max_attacker_responses=run_config.max_explanation_attacker_responses,
            max_alternatives=run_config.max_explanation_alternatives,
        ),
    )

    warnings = _warnings(
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        defender_bundle_result=defender_bundle_result,
        attacker_bundle_result=attacker_bundle_result,
        solver_warnings=solver_result.warnings,
        recommendation_warnings=recommendation_result.warnings,
        explanation_warnings=explanation_result.warnings,
    )
    unsupported_items = _unsupported_items(
        defender_candidates=defender_candidates,
        attacker_candidates=attacker_candidates,
        defender_bundle_result=defender_bundle_result,
        attacker_bundle_result=attacker_bundle_result,
        solver_result=solver_result,
        recommendation_unsupported=recommendation_result.unsupported_reason_codes,
        explanation_unsupported=explanation_result.unsupported_items,
    )

    return ScenarioRunResult(
        scenario_id=scenario.id,
        scenario_title=scenario.title,
        scenario_metadata=scenario.metadata.model_dump(mode="python"),
        graph_summary=_graph_summary(graph),
        belief_summary=_belief_summary(belief),
        candidate_counts={
            "defender_total": len(defender_candidates),
            "defender_applicable": _applicable_count(defender_candidates),
            "attacker_total": len(attacker_candidates),
            "attacker_applicable": _applicable_count(attacker_candidates),
        },
        bundle_counts={
            "defender_total": defender_bundle_result.bundle_count,
            "defender_skipped": defender_bundle_result.skipped_count,
            "attacker_total": attacker_bundle_result.bundle_count,
            "attacker_skipped": attacker_bundle_result.skipped_count,
        },
        solver_result=solver_result,
        recommendation_result=recommendation_result,
        explanation_result=explanation_result,
        warnings=warnings,
        unsupported_items=unsupported_items,
    )


def _run_stage(stage: str, operation):
    try:
        return operation()
    except Exception as exc:
        raise ScenarioRunError(f"Scenario runner failed at stage '{stage}': {exc}", stage=stage) from exc


def _graph_summary(graph: IncidentGraph) -> dict[str, Any]:
    return {
        "scenario_id": graph.scenario_id,
        "node_count": graph.node_count,
        "edge_count": graph.edge_count,
        "attack_path_edge_count": len(graph.attack_path_edges()),
    }


def _belief_summary(belief: BeliefState) -> dict[str, Any]:
    return {
        "time_step": belief.time_step,
        "access_belief_count": len(belief.access_belief),
        "ioc_belief_count": len(belief.ioc_belief),
        "edge_usage_belief_count": len(belief.edge_usage_belief),
        "attacker_type_count": len(belief.attacker_type_belief),
        "attacker_goal_count": len(belief.attacker_goal_belief),
    }


def _applicable_count(candidates) -> int:
    return sum(candidate.applicability_status is CandidateApplicabilityStatus.APPLICABLE for candidate in candidates)


def _warnings(
    *,
    defender_candidates: list[DefenderActionCandidate],
    attacker_candidates: list[AttackerActionCandidate],
    defender_bundle_result: BundleGenerationResult,
    attacker_bundle_result: BundleGenerationResult,
    solver_warnings: tuple[str, ...],
    recommendation_warnings: tuple[str, ...],
    explanation_warnings: tuple[str, ...],
) -> tuple[str, ...]:
    warnings = [
        *_candidate_warnings("defender", defender_candidates),
        *_candidate_warnings("attacker", attacker_candidates),
        *_bundle_warnings("defender", defender_bundle_result),
        *_bundle_warnings("attacker", attacker_bundle_result),
        *solver_warnings,
        *recommendation_warnings,
        *explanation_warnings,
    ]
    return tuple(dict.fromkeys(warnings))


def _unsupported_items(
    *,
    defender_candidates: list[DefenderActionCandidate],
    attacker_candidates: list[AttackerActionCandidate],
    defender_bundle_result: BundleGenerationResult,
    attacker_bundle_result: BundleGenerationResult,
    solver_result,
    recommendation_unsupported: tuple[str, ...],
    explanation_unsupported: tuple[str, ...],
) -> tuple[str, ...]:
    items = [
        *_unsupported_candidate_items("defender", defender_candidates),
        *_unsupported_candidate_items("attacker", attacker_candidates),
        *_skipped_bundle_items("defender", defender_bundle_result),
        *_skipped_bundle_items("attacker", attacker_bundle_result),
        *(
            f"{component.evaluator}:{component.component}:{component.reason}"
            for component in solver_result.unsupported_components
        ),
        *recommendation_unsupported,
        *explanation_unsupported,
    ]
    return tuple(dict.fromkeys(items))


def _candidate_warnings(
    actor: str,
    candidates: list[DefenderActionCandidate] | list[AttackerActionCandidate],
) -> tuple[str, ...]:
    return tuple(
        f"{actor} candidate '{candidate.candidate_id}' is {candidate.applicability_status.value}"
        for candidate in candidates
        if candidate.applicability_status is not CandidateApplicabilityStatus.APPLICABLE
    )


def _unsupported_candidate_items(
    actor: str,
    candidates: list[DefenderActionCandidate] | list[AttackerActionCandidate],
) -> tuple[str, ...]:
    return tuple(
        f"{actor}_candidate:{candidate.candidate_id}:unsupported_condition"
        for candidate in candidates
        if candidate.applicability_status is CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION
    )


def _bundle_warnings(actor: str, result: BundleGenerationResult) -> tuple[str, ...]:
    return tuple(
        f"{actor} bundle skipped {','.join(skip.candidate_ids)}: {skip.reason}"
        for skip in result.skipped
    )


def _skipped_bundle_items(actor: str, result: BundleGenerationResult) -> tuple[str, ...]:
    return tuple(
        f"{actor}_bundle_skipped:{','.join(skip.candidate_ids)}:{skip.reason}"
        for skip in result.skipped
    )
