"""Errors for deterministic loss and utility evaluation."""


class EvaluationError(Exception):
    """Base class for evaluation-layer errors."""


class InvalidEvaluationConfigError(EvaluationError):
    """Raised when an evaluation config contains invalid values."""


class InvalidEvaluationBundleError(EvaluationError):
    """Raised when bundle roles do not match the requested evaluator."""


class InvalidAttackerResponseConfigError(EvaluationError):
    """Raised when attacker response configuration is invalid."""
