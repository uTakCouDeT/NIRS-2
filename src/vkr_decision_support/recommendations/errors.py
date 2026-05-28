"""Errors for recommendation assembly."""


class RecommendationAssemblyError(Exception):
    """Base error for recommendation assembly failures."""


class InvalidRecommendationAssemblyConfigError(ValueError, RecommendationAssemblyError):
    """Raised when recommendation assembly configuration is invalid."""
