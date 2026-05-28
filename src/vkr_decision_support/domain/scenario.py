"""Scenario schema without loading or graph-building logic."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from vkr_decision_support.domain.actions import AttackerAction, DefenderAction
from vkr_decision_support.domain.graph import ScenarioGraph
from vkr_decision_support.domain.observations import Observation
from vkr_decision_support.domain.state import BeliefState, TrueState


class ScenarioMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    tags: list[str] = Field(default_factory=list)
    difficulty: str | None = None


class ActionCatalogs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    defender: list[DefenderAction] = Field(default_factory=list)
    attacker: list[AttackerAction] = Field(default_factory=list)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default="1.0", min_length=1)
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str | None = None
    metadata: ScenarioMetadata
    graph: ScenarioGraph
    initial_true_state: TrueState | None = None
    initial_belief: BeliefState | None = None
    initial_observations: list[Observation] = Field(default_factory=list)
    action_catalogs: ActionCatalogs = Field(default_factory=ActionCatalogs)
    budgets: dict[str, float] = Field(default_factory=dict)
    terminal_conditions: dict[str, Any] = Field(default_factory=dict)
    expected_behavior: dict[str, Any] = Field(default_factory=dict)
