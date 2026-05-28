"""Game-layer evaluation errors."""


class TransitionEvaluationError(Exception):
    """Base class for transition evaluation errors."""


class InvalidTransitionConfigError(TransitionEvaluationError):
    """Raised when transition evaluation configuration is malformed."""


class MissingTransitionCandidateError(TransitionEvaluationError):
    """Raised when a bundle references a primitive candidate that is not available."""


class InvalidTransitionBundleError(TransitionEvaluationError):
    """Raised when transition evaluation receives a bundle with an unexpected actor."""
