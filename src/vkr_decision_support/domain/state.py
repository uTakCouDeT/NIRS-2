"""True-state and belief-state schemas."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vkr_decision_support.domain.enums import AccessLevel

_DISTRIBUTION_TOLERANCE = 1e-6


class AccessLevelDistribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    no_access: float = Field(ge=0.0, le=1.0)
    user: float = Field(ge=0.0, le=1.0)
    privileged: float = Field(ge=0.0, le=1.0)
    persistent: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def probabilities_sum_to_one(self) -> "AccessLevelDistribution":
        total = self.no_access + self.user + self.privileged + self.persistent
        if abs(total - 1.0) > _DISTRIBUTION_TOLERANCE:
            raise ValueError("access level probabilities must sum to 1.0")
        return self

    @property
    def p_compromised(self) -> float:
        return self.user + self.privileged + self.persistent

    def probability_for(self, level: AccessLevel) -> float:
        return {
            AccessLevel.NO_ACCESS: self.no_access,
            AccessLevel.USER: self.user,
            AccessLevel.PRIVILEGED: self.privileged,
            AccessLevel.PERSISTENT: self.persistent,
        }[level]


class IocBelief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    malicious_probability: float = Field(ge=0.0, le=1.0)


class EdgeUsageBelief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    used_by_attacker_probability: float = Field(ge=0.0, le=1.0)


class TrueState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_step: int = Field(ge=0)
    access: dict[str, AccessLevel] = Field(default_factory=dict)
    defenses: dict[str, dict[str, Any]] = Field(default_factory=dict)
    attacker: dict[str, Any] = Field(default_factory=dict)
    ioc_state: dict[str, dict[str, Any]] = Field(default_factory=dict)
    edge_usage: dict[str, str] = Field(default_factory=dict)
    action_progress: dict[str, dict[str, Any]] = Field(default_factory=dict)
    incident_phase: str | None = None
    history: dict[str, Any] = Field(default_factory=dict)


class BeliefState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_step: int = Field(ge=0)
    access_belief: dict[str, AccessLevelDistribution] = Field(default_factory=dict)
    attacker_type_belief: dict[str, float] = Field(default_factory=dict)
    attacker_goal_belief: dict[str, float] = Field(default_factory=dict)
    ioc_belief: dict[str, IocBelief] = Field(default_factory=dict)
    edge_usage_belief: dict[str, EdgeUsageBelief] = Field(default_factory=dict)
    uncertainty_indicators: dict[str, Any] = Field(default_factory=dict)

    @field_validator("attacker_type_belief", "attacker_goal_belief")
    @classmethod
    def validate_distribution(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            return value
        for key, probability in value.items():
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{key} probability must be within [0, 1]")
        if abs(sum(value.values()) - 1.0) > _DISTRIBUTION_TOLERANCE:
            raise ValueError("distribution probabilities must sum to 1.0")
        return value
