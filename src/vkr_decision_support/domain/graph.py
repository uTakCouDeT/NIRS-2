"""Graph schemas for corporate network and incident context."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vkr_decision_support.domain.enums import Criticality, EdgeType, NodeType


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: NodeType
    display_name: str | None = None
    criticality: Criticality
    business_value: float = Field(ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    type: EdgeType
    directed: bool = True
    active: bool = True
    confidence: float = Field(ge=0.0, le=1.0)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    @field_validator("parameters")
    @classmethod
    def validate_probability_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key, item in value.items():
            if _is_probability_like(key) and isinstance(item, int | float):
                if not 0.0 <= float(item) <= 1.0:
                    raise ValueError(f"{key} must be within [0, 1]")
        return value


class ScenarioGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nodes: list[GraphNode]
    edges: list[GraphEdge] = Field(default_factory=list)


def _is_probability_like(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in ("probability", "confidence", "likelihood", "risk"))
