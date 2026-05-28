"""Solver configuration and result schemas."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SolverConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default="1.0", min_length=1)
    id: str = Field(min_length=1)
    planning: dict[str, Any] = Field(default_factory=dict)
    candidate_reduction: dict[str, Any] = Field(default_factory=dict)
    attacker_response: dict[str, Any] = Field(default_factory=dict)
    mcts: dict[str, Any] = Field(default_factory=dict)
    evaluator: dict[str, Any] = Field(default_factory=dict)
    random: dict[str, Any] = Field(default_factory=dict)


class BundleStatistics(BaseModel):
    model_config = ConfigDict(extra="allow")

    simulations: int = Field(default=0, ge=0)
    expected_loss: float = Field(ge=0.0)
    worst_case_loss: float = Field(ge=0.0)
    regret: float = Field(default=0.0, ge=0.0)
    defender_success_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    attacker_success_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    average_response_cost: float = Field(default=0.0, ge=0.0)
    average_downtime_cost: float = Field(default=0.0, ge=0.0)
    information_gain: float = Field(default=0.0, ge=0.0, le=1.0)


class SolverResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    scenario_id: str = Field(min_length=1)
    solver_config_id: str = Field(min_length=1)
    time_step: int = Field(ge=0)
    recommended_bundle_id: str = Field(min_length=1)
    candidate_statistics: dict[str, BundleStatistics] = Field(default_factory=dict)
    trace_summary: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
