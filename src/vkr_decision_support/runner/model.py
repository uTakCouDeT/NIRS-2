"""Typed models for the MVP scenario runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from vkr_decision_support.bundles import BundleGenerationConfig
from vkr_decision_support.candidates import AttackerCandidateGenerationConfig, DefenderCandidateGenerationConfig
from vkr_decision_support.evaluation import AttackerResponseConfig, EvaluationConfig
from vkr_decision_support.explanation import OneStepRecommendationExplanation
from vkr_decision_support.game import TransitionEvaluationConfig
from vkr_decision_support.recommendations import RecommendationAssemblyConfig, RecommendationAssemblyResult
from vkr_decision_support.safety import SafetyEvaluationConfig
from vkr_decision_support.solver import OneStepSolverConfig, OneStepSolverResult


@dataclass(frozen=True, slots=True)
class ScenarioRunConfig:
    """Configuration references for the thin MVP scenario runner."""

    defender_candidate_config: DefenderCandidateGenerationConfig | None = None
    attacker_candidate_config: AttackerCandidateGenerationConfig | None = None
    bundle_config: BundleGenerationConfig | None = None
    safety_config: SafetyEvaluationConfig | None = None
    transition_config: TransitionEvaluationConfig | None = None
    evaluation_config: EvaluationConfig | None = None
    attacker_response_config: AttackerResponseConfig | None = None
    solver_config: OneStepSolverConfig | None = None
    recommendation_config: RecommendationAssemblyConfig | None = None
    max_explanation_attacker_responses: int = 3
    max_explanation_alternatives: int = 3

    def __post_init__(self) -> None:
        _validate_positive_int(
            self.max_explanation_attacker_responses,
            label="max_explanation_attacker_responses",
        )
        _validate_positive_int(
            self.max_explanation_alternatives,
            label="max_explanation_alternatives",
        )


@dataclass(frozen=True, slots=True)
class ScenarioRunResult:
    """End-to-end MVP scenario run result."""

    scenario_id: str
    scenario_title: str
    scenario_metadata: Mapping[str, Any]
    graph_summary: Mapping[str, Any]
    belief_summary: Mapping[str, Any]
    candidate_counts: Mapping[str, int]
    bundle_counts: Mapping[str, int]
    solver_result: OneStepSolverResult
    recommendation_result: RecommendationAssemblyResult
    explanation_result: OneStepRecommendationExplanation
    warnings: tuple[str, ...] = ()
    unsupported_items: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_metadata", MappingProxyType(dict(self.scenario_metadata)))
        object.__setattr__(self, "graph_summary", MappingProxyType(dict(self.graph_summary)))
        object.__setattr__(self, "belief_summary", MappingProxyType(dict(self.belief_summary)))
        object.__setattr__(self, "candidate_counts", MappingProxyType(dict(self.candidate_counts)))
        object.__setattr__(self, "bundle_counts", MappingProxyType(dict(self.bundle_counts)))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "unsupported_items", tuple(self.unsupported_items))


def _validate_positive_int(value: Any, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer.")
    if value < 1:
        raise ValueError(f"{label} must be at least 1.")
