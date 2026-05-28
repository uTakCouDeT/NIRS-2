"""Action and action-bundle schemas."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vkr_decision_support.domain.enums import ActionEffectType, Actor, NodeType


class ActionCosts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resource_cost: float = Field(default=0.0, ge=0.0)
    operational_cost: float = Field(default=0.0, ge=0.0)
    downtime_cost: float = Field(default=0.0, ge=0.0)
    evidence_loss_risk: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def total(self) -> float:
        return self.resource_cost + self.operational_cost + self.downtime_cost


class ActionEffect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: ActionEffectType
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("parameters")
    @classmethod
    def validate_probability_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_probability_like_mapping(value)
        return value


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    actor: Actor
    name: str | None = None
    target_type: NodeType
    duration: int = Field(default=0, ge=0)
    costs: ActionCosts = Field(default_factory=ActionCosts)
    preconditions: list[dict[str, Any]] = Field(default_factory=list)
    effects: list[ActionEffect] = Field(default_factory=list)
    safety_constraints: list[dict[str, Any]] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("parameters")
    @classmethod
    def validate_probability_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_probability_like_mapping(value)
        return value

    @property
    def total_cost(self) -> float:
        return self.costs.total


class DefenderAction(Action):
    actor: Actor = Actor.DEFENDER

    @model_validator(mode="after")
    def actor_must_be_defender(self) -> "DefenderAction":
        if self.actor is not Actor.DEFENDER:
            raise ValueError("defender action must have actor=defender")
        return self


class AttackerAction(Action):
    actor: Actor = Actor.ATTACKER

    @model_validator(mode="after")
    def actor_must_be_attacker(self) -> "AttackerAction":
        if self.actor is not Actor.ATTACKER:
            raise ValueError("attacker action must have actor=attacker")
        return self


class ActionTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str = Field(min_length=1)
    target: str = Field(min_length=1)


class ActionBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    actor: Actor
    actions: list[Action] = Field(min_length=1)
    targets: list[ActionTarget] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def actions_match_actor(self) -> "ActionBundle":
        mismatches = [action.id for action in self.actions if action.actor is not self.actor]
        if mismatches:
            raise ValueError(f"bundle actions must match actor: {mismatches}")
        return self

    @property
    def total_cost(self) -> float:
        return sum(action.total_cost for action in self.actions)


def _validate_probability_like_mapping(value: dict[str, Any]) -> None:
    for key, item in value.items():
        if isinstance(item, dict):
            _validate_probability_like_mapping(item)
        elif _is_probability_like(key) and isinstance(item, int | float):
            if not 0.0 <= float(item) <= 1.0:
                raise ValueError(f"{key} must be within [0, 1]")


def _is_probability_like(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in ("probability", "confidence", "likelihood", "risk"))
