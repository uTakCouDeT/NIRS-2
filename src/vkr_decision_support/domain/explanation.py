"""Structured explanation schema."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Explanation(BaseModel):
    model_config = ConfigDict(extra="allow")

    recommendation_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    selected_bundle_summary: dict[str, Any] = Field(default_factory=dict)
    belief_factors: list[dict[str, Any]] = Field(default_factory=list)
    observation_factors: list[dict[str, Any]] = Field(default_factory=list)
    graph_factors: list[dict[str, Any]] = Field(default_factory=list)
    attacker_response_factors: list[dict[str, Any]] = Field(default_factory=list)
    loss_breakdown: dict[str, float] = Field(default_factory=dict)
    multi_criteria_factors: list[dict[str, Any]] = Field(default_factory=list)
    safety_factors: list[dict[str, Any]] = Field(default_factory=list)
    alternatives: list[dict[str, Any]] = Field(default_factory=list)
    sensitivity_notes: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty_notes: list[dict[str, Any]] = Field(default_factory=list)
