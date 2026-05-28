"""Observation schemas for normalized incident signals."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vkr_decision_support.domain.enums import ObservationType


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    time_step: int = Field(ge=0)
    type: ObservationType
    source: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    likelihood_profile: str | None = None
    related_nodes: list[str] = Field(default_factory=list)
    related_edges: list[str] = Field(default_factory=list)
    related_iocs: list[str] = Field(default_factory=list)
    correlation_group: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def has_related_reference(self) -> "Observation":
        if not (self.related_nodes or self.related_edges or self.related_iocs):
            raise ValueError("observation must reference at least one node, edge or IOC")
        return self
