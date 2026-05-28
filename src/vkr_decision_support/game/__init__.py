"""Game-model helpers for transition evaluation."""

from vkr_decision_support.game.errors import (
    InvalidTransitionBundleError,
    InvalidTransitionConfigError,
    MissingTransitionCandidateError,
    TransitionEvaluationError,
)
from vkr_decision_support.game.model import (
    AttackerActionTransitionResult,
    DefenderTransitionEffect,
    PredictedCompromiseChange,
    TransitionEvaluationConfig,
    TransitionEvaluationResult,
    UnsupportedTransitionEffect,
    clamp_probability,
)
from vkr_decision_support.game.transition import evaluate_transition

__all__ = [
    "AttackerActionTransitionResult",
    "DefenderTransitionEffect",
    "InvalidTransitionBundleError",
    "InvalidTransitionConfigError",
    "MissingTransitionCandidateError",
    "PredictedCompromiseChange",
    "TransitionEvaluationConfig",
    "TransitionEvaluationError",
    "TransitionEvaluationResult",
    "UnsupportedTransitionEffect",
    "clamp_probability",
    "evaluate_transition",
]
