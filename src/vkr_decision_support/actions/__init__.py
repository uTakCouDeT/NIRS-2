"""Action catalog access layer."""

from vkr_decision_support.actions.catalog import ActionCatalog, build_action_catalog
from vkr_decision_support.actions.errors import (
    ActionCatalogBuildError,
    ActionCatalogError,
    DuplicateActionIdError,
    MissingActionIdError,
    UnknownActionError,
)
from vkr_decision_support.actions.queries import (
    actions_by_actor,
    actions_by_category,
    actions_by_target_type,
    attacker_actions,
    compatible_with_node,
    compatible_with_target,
    compatible_with_target_type,
    defender_actions,
    get_action,
)

__all__ = [
    "ActionCatalog",
    "ActionCatalogBuildError",
    "ActionCatalogError",
    "DuplicateActionIdError",
    "MissingActionIdError",
    "UnknownActionError",
    "actions_by_actor",
    "actions_by_category",
    "actions_by_target_type",
    "attacker_actions",
    "build_action_catalog",
    "compatible_with_node",
    "compatible_with_target",
    "compatible_with_target_type",
    "defender_actions",
    "get_action",
]
