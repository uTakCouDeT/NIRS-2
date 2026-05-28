"""Structured explanation builder."""

from vkr_decision_support.explanation.builder import build_explanation
from vkr_decision_support.explanation.errors import ExplanationBuildError
from vkr_decision_support.explanation.model import (
    OneStepRecommendationExplanation,
    SelectedActionExplanation,
)

__all__ = [
    "ExplanationBuildError",
    "OneStepRecommendationExplanation",
    "SelectedActionExplanation",
    "build_explanation",
]
