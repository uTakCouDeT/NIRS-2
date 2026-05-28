"""Errors for the one-step solver layer."""


class OneStepSolverError(Exception):
    """Base error for one-step solver failures."""


class InvalidOneStepSolverConfigError(ValueError, OneStepSolverError):
    """Raised when the one-step solver configuration is invalid."""
