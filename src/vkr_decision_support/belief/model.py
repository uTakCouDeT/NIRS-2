"""Small belief update result objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from vkr_decision_support.domain import BeliefState


class BeliefUpdateStatus(str, Enum):
    UPDATED = "updated"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class BeliefUpdateResult:
    belief: BeliefState
    status: BeliefUpdateStatus
    reason: str
    observation_id: str
    updated_node_id: str | None = None
    prior_compromised_probability: float | None = None
    posterior_compromised_probability: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def updated(self) -> bool:
        return self.status is BeliefUpdateStatus.UPDATED
