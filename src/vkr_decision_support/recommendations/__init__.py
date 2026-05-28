"""Recommendation assembly layer."""

from vkr_decision_support.recommendations.assembler import assemble_recommendations
from vkr_decision_support.recommendations.errors import (
    InvalidRecommendationAssemblyConfigError,
    RecommendationAssemblyError,
)
from vkr_decision_support.recommendations.model import (
    RecommendationAssemblyConfig,
    RecommendationAssemblyResult,
    RecommendationOption,
    RecommendationProfile,
)

__all__ = [
    "InvalidRecommendationAssemblyConfigError",
    "RecommendationAssemblyConfig",
    "RecommendationAssemblyError",
    "RecommendationAssemblyResult",
    "RecommendationOption",
    "RecommendationProfile",
    "assemble_recommendations",
]
