"""Standalone action catalog query helpers."""

from vkr_decision_support.actions.catalog import ActionCatalog
from vkr_decision_support.domain import Action, Actor, GraphEdge, GraphNode, NodeType


def get_action(catalog: ActionCatalog, action_id: str) -> Action:
    return catalog.get(action_id)


def defender_actions(catalog: ActionCatalog) -> tuple[Action, ...]:
    return catalog.defender_actions()


def attacker_actions(catalog: ActionCatalog) -> tuple[Action, ...]:
    return catalog.attacker_actions()


def actions_by_actor(catalog: ActionCatalog, actor: Actor | str) -> tuple[Action, ...]:
    return catalog.by_actor(actor)


def actions_by_target_type(catalog: ActionCatalog, target_type: NodeType | str) -> tuple[Action, ...]:
    return catalog.by_target_type(target_type)


def compatible_with_target_type(catalog: ActionCatalog, target_type: NodeType | str) -> tuple[Action, ...]:
    return catalog.compatible_with_target_type(target_type)


def compatible_with_node(catalog: ActionCatalog, node: GraphNode) -> tuple[Action, ...]:
    return catalog.compatible_with_node(node)


def compatible_with_target(
    catalog: ActionCatalog,
    target: GraphNode | GraphEdge | NodeType | str,
) -> tuple[Action, ...]:
    return catalog.compatible_with_target(target)


def actions_by_category(catalog: ActionCatalog, category: str) -> tuple[Action, ...]:
    return catalog.by_category(category)
