"""Action catalog abstraction over validated scenario action definitions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from vkr_decision_support.actions.errors import (
    DuplicateActionIdError,
    MissingActionIdError,
    UnknownActionError,
)
from vkr_decision_support.domain import Action, Actor, GraphEdge, GraphNode, NodeType, Scenario


@dataclass(frozen=True, slots=True)
class ActionCatalog:
    """Deterministic indexes over scenario action definitions."""

    scenario_id: str
    actions: Mapping[str, Action] = field(default_factory=dict)
    defender_action_ids: tuple[str, ...] = ()
    attacker_action_ids: tuple[str, ...] = ()

    @property
    def action_count(self) -> int:
        return len(self.actions)

    @property
    def action_ids(self) -> tuple[str, ...]:
        return tuple(self.actions)

    def get(self, action_id: str) -> Action:
        try:
            return self.actions[action_id]
        except KeyError as exc:
            raise UnknownActionError(f"Unknown action '{action_id}'.") from exc

    def defender_actions(self) -> tuple[Action, ...]:
        return tuple(self.actions[action_id] for action_id in self.defender_action_ids)

    def attacker_actions(self) -> tuple[Action, ...]:
        return tuple(self.actions[action_id] for action_id in self.attacker_action_ids)

    def by_actor(self, actor: Actor | str) -> tuple[Action, ...]:
        actor_value = Actor(actor)
        if actor_value is Actor.DEFENDER:
            return self.defender_actions()
        return self.attacker_actions()

    def by_target_type(self, target_type: NodeType | str) -> tuple[Action, ...]:
        expected_type = NodeType(target_type)
        return tuple(action for action in self.actions.values() if action.target_type == expected_type)

    def compatible_with_target_type(self, target_type: NodeType | str) -> tuple[Action, ...]:
        return self.by_target_type(target_type)

    def compatible_with_node(self, node: GraphNode) -> tuple[Action, ...]:
        return self.compatible_with_target_type(node.type)

    def compatible_with_target(
        self,
        target: GraphNode | GraphEdge | NodeType | str,
    ) -> tuple[Action, ...]:
        if isinstance(target, GraphNode):
            return self.compatible_with_node(target)
        if isinstance(target, GraphEdge):
            return ()
        return self.compatible_with_target_type(target)

    def by_category(self, category: str) -> tuple[Action, ...]:
        return tuple(action for action in self.actions.values() if action.parameters.get("category") == category)


def build_action_catalog(scenario: Scenario) -> ActionCatalog:
    actions, defender_ids, attacker_ids = _index_actions(
        scenario.action_catalogs.defender,
        scenario.action_catalogs.attacker,
    )
    return ActionCatalog(
        scenario_id=scenario.id,
        actions=MappingProxyType(actions),
        defender_action_ids=tuple(defender_ids),
        attacker_action_ids=tuple(attacker_ids),
    )


def _index_actions(
    defender_actions: Iterable[Action],
    attacker_actions: Iterable[Action],
) -> tuple[dict[str, Action], list[str], list[str]]:
    indexed: dict[str, Action] = {}
    defender_ids: list[str] = []
    attacker_ids: list[str] = []

    for action in defender_actions:
        _add_action(indexed, defender_ids, action, label="defender")

    for action in attacker_actions:
        _add_action(indexed, attacker_ids, action, label="attacker")

    return indexed, defender_ids, attacker_ids


def _add_action(indexed: dict[str, Action], action_ids: list[str], action: Action, *, label: str) -> None:
    if not action.id:
        raise MissingActionIdError(f"{label} action is missing an id.")
    if action.id in indexed:
        raise DuplicateActionIdError(f"Duplicate action id '{action.id}'.")

    indexed[action.id] = action
    action_ids.append(action.id)
