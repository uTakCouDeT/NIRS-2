"""Candidate-generation layer errors."""


class CandidateGenerationError(Exception):
    """Base class for candidate-generation errors."""


class InvalidCandidateGenerationConfigError(CandidateGenerationError):
    """Raised when candidate-generation configuration is invalid."""
