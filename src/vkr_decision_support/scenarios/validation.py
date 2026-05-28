"""Structural scenario validation outside the Pydantic schema layer."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from vkr_decision_support.domain import Scenario
from vkr_decision_support.scenarios.errors import ScenarioValidationError

_EXTERNAL_REFERENCE_PREFIXES = ("external:", "ti:", "raw:")


def validate_scenario_structure(scenario: Scenario) -> None:
    node_ids = _unique_ids((node.id for node in scenario.graph.nodes), "graph node")
    edge_ids = _unique_ids((edge.id for edge in scenario.graph.edges), "graph edge")

    for edge in scenario.graph.edges:
        if edge.source not in node_ids:
            raise ScenarioValidationError(f"Edge '{edge.id}' references unknown source node '{edge.source}'.")
        if edge.target not in node_ids:
            raise ScenarioValidationError(f"Edge '{edge.id}' references unknown target node '{edge.target}'.")

    for observation in scenario.initial_observations:
        for node_id in observation.related_nodes:
            if node_id not in node_ids and not _is_external_reference(node_id):
                raise ScenarioValidationError(
                    f"Observation '{observation.id}' references unknown node '{node_id}'."
                )
        for ioc_id in observation.related_iocs:
            if ioc_id not in node_ids and not _is_external_reference(ioc_id):
                raise ScenarioValidationError(f"Observation '{observation.id}' references unknown IOC '{ioc_id}'.")
        for edge_id in observation.related_edges:
            if edge_id not in edge_ids:
                raise ScenarioValidationError(f"Observation '{observation.id}' references unknown edge '{edge_id}'.")

    if scenario.initial_belief is not None:
        for node_id in scenario.initial_belief.access_belief:
            if node_id not in node_ids:
                raise ScenarioValidationError(f"Initial belief references unknown node '{node_id}'.")
        for ioc_id in scenario.initial_belief.ioc_belief:
            if ioc_id not in node_ids:
                raise ScenarioValidationError(f"Initial IOC belief references unknown node '{ioc_id}'.")
        for edge_id in scenario.initial_belief.edge_usage_belief:
            if edge_id not in edge_ids:
                raise ScenarioValidationError(f"Initial edge-usage belief references unknown edge '{edge_id}'.")

    action_ids = {action.id for action in scenario.action_catalogs.defender}
    action_ids.update(action.id for action in scenario.action_catalogs.attacker)
    _validate_action_bundle_references(scenario, action_ids)


def _unique_ids(ids: Iterable[str], label: str) -> set[str]:
    seen: set[str] = set()
    for item_id in ids:
        if item_id in seen:
            raise ScenarioValidationError(f"Duplicate {label} id '{item_id}'.")
        seen.add(item_id)
    return seen


def _is_external_reference(reference: str) -> bool:
    return reference.startswith(_EXTERNAL_REFERENCE_PREFIXES)


def _validate_action_bundle_references(scenario: Scenario, action_ids: set[str]) -> None:
    action_bundles = _extra_value(scenario, "action_bundles", default=[])
    if action_bundles is None:
        return
    if not isinstance(action_bundles, list):
        raise ScenarioValidationError("action_bundles must be a list when present.")

    for bundle in action_bundles:
        if not isinstance(bundle, dict):
            raise ScenarioValidationError("Each action bundle must be an object.")
        bundle_id = str(bundle.get("id", "<unknown>"))
        for action_id in _iter_bundle_action_ids(bundle):
            if action_id not in action_ids:
                raise ScenarioValidationError(
                    f"Action bundle '{bundle_id}' references unknown action '{action_id}'."
                )


def _iter_bundle_action_ids(bundle: dict[str, Any]) -> Iterable[str]:
    for item in bundle.get("actions", []):
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict) and "action_id" in item:
            yield str(item["action_id"])
    for item in bundle.get("targets", []):
        if isinstance(item, dict) and "action_id" in item:
            yield str(item["action_id"])


def _extra_value(scenario: Scenario, key: str, default: Any = None) -> Any:
    extra = getattr(scenario, "model_extra", None) or {}
    return extra.get(key, default)
