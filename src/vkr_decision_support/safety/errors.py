"""Safety evaluation errors."""


class SafetyEvaluationError(Exception):
    """Base class for safety evaluation errors."""


class InvalidSafetyConfigError(SafetyEvaluationError):
    """Raised when safety evaluator configuration is malformed."""


class UnsupportedSafetyRuleConditionError(SafetyEvaluationError):
    """Raised when a policy rule uses an unsupported condition key."""


class MissingPrimitiveCandidateError(SafetyEvaluationError):
    """Raised when bundle evaluation references a missing primitive candidate."""


class NonDefenderSafetyEvaluationError(SafetyEvaluationError):
    """Raised when defender-only safety evaluation receives a non-defender object."""
