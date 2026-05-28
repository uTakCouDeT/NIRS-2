"""Safety evaluation layer for defender candidates and bundles."""

from vkr_decision_support.safety.errors import (
    InvalidSafetyConfigError,
    MissingPrimitiveCandidateError,
    NonDefenderSafetyEvaluationError,
    SafetyEvaluationError,
    UnsupportedSafetyRuleConditionError,
)
from vkr_decision_support.safety.evaluator import (
    SafetyEvaluator,
    aggregate_bundle_safety,
    evaluate_defender_bundle_safety,
    evaluate_defender_candidate_safety,
)
from vkr_decision_support.safety.model import (
    BundleSafetyEvaluation,
    PrimitiveSafetyEvaluation,
    SafetyEvaluationConfig,
    SafetyReason,
    ordered_reasons,
    reason_messages,
    status_rank,
    strictest_status,
)

__all__ = [
    "BundleSafetyEvaluation",
    "InvalidSafetyConfigError",
    "MissingPrimitiveCandidateError",
    "NonDefenderSafetyEvaluationError",
    "PrimitiveSafetyEvaluation",
    "SafetyEvaluationConfig",
    "SafetyEvaluationError",
    "SafetyEvaluator",
    "SafetyReason",
    "UnsupportedSafetyRuleConditionError",
    "aggregate_bundle_safety",
    "evaluate_defender_bundle_safety",
    "evaluate_defender_candidate_safety",
    "ordered_reasons",
    "reason_messages",
    "status_rank",
    "strictest_status",
]
