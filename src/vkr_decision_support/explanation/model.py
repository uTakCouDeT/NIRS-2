"""Typed structured explanation models for MVP recommendations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class SelectedActionExplanation:
    """One primitive defender action included in the selected bundle."""

    candidate_id: str
    action_id: str
    target_id: str
    action_index: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class OneStepRecommendationExplanation:
    """Structured, inspectable explanation for one assembled recommendation."""

    selected_bundle_id: str | None
    selected_actions: tuple[SelectedActionExplanation, ...]
    recommendation_status: str
    safety_summary: Mapping[str, Any]
    loss_summary: Mapping[str, Any]
    attacker_response_summary: tuple[Mapping[str, Any], ...]
    belief_factors: tuple[Mapping[str, Any], ...] = ()
    candidate_reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    alternative_summary: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    unsupported_items: tuple[str, ...] = ()
    notes: tuple[str, ...] = (
        "explanation builder is deterministic and side-effect free",
        "explanation builder copies already computed recommendation and solver data",
        "explanation builder does not generate a natural-language narrative report",
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "selected_actions", tuple(self.selected_actions))
        object.__setattr__(self, "safety_summary", MappingProxyType(dict(self.safety_summary)))
        object.__setattr__(self, "loss_summary", MappingProxyType(dict(self.loss_summary)))
        object.__setattr__(
            self,
            "attacker_response_summary",
            tuple(MappingProxyType(dict(item)) for item in self.attacker_response_summary),
        )
        object.__setattr__(
            self,
            "belief_factors",
            tuple(MappingProxyType(dict(item)) for item in self.belief_factors),
        )
        object.__setattr__(
            self,
            "candidate_reasons",
            MappingProxyType({key: tuple(value) for key, value in self.candidate_reasons.items()}),
        )
        object.__setattr__(
            self,
            "alternative_summary",
            tuple(MappingProxyType(dict(item)) for item in self.alternative_summary),
        )
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "unsupported_items", tuple(self.unsupported_items))
        object.__setattr__(self, "notes", tuple(self.notes))
