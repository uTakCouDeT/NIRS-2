"""Safety policy schemas without evaluator logic."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vkr_decision_support.domain.enums import SafetyStatus


class SafetyRule(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    action_id: str | None = None
    condition: dict[str, Any] = Field(default_factory=dict)
    result: SafetyStatus
    reason: str = Field(min_length=1)


class SafetyPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0", min_length=1)
    id: str = Field(min_length=1)
    statuses: list[SafetyStatus] = Field(default_factory=lambda: list(SafetyStatus))
    rules: list[SafetyRule] = Field(default_factory=list)

    @field_validator("statuses")
    @classmethod
    def statuses_must_not_be_empty(cls, value: list[SafetyStatus]) -> list[SafetyStatus]:
        if not value:
            raise ValueError("safety policy must define at least one status")
        return value
