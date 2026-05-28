"""Recommendation schemas."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from vkr_decision_support.domain.actions import ActionBundle
from vkr_decision_support.domain.enums import SafetyStatus


class RecommendationSafety(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: SafetyStatus
    reasons: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    time_step: int = Field(ge=0)
    selected_bundle: ActionBundle
    scores: dict[str, float] = Field(default_factory=dict)
    safety: RecommendationSafety
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    conditional_next_steps: list[dict[str, Any]] = Field(default_factory=list)
