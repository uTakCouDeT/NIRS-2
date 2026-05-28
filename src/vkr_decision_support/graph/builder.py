"""Build in-memory incident graphs from validated scenarios."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from vkr_decision_support.domain import GraphEdge, GraphNode, Scenario
from vkr_decision_support.graph.errors import (
    DanglingEdgeReferenceError,
    DuplicateEdgeIdError,
    DuplicateNodeIdError,
)
from vkr_decision_support.graph.model import IncidentGraph


def build_graph(scenario: Scenario) -> IncidentGraph:
    nodes = _index_nodes(scenario.graph.nodes)
    edges, outgoing_edge_ids, incoming_edge_ids = _index_edges(scenario.graph.edges, nodes)

    return IncidentGraph(
        scenario_id=scenario.id,
        schema_version=scenario.schema_version,
        scenario_title=scenario.title,
        scenario_description=scenario.description,
        scenario_metadata=_freeze_mapping(scenario.metadata.model_dump(mode="python")),
        scenario_extra=_freeze_mapping(dict(getattr(scenario, "model_extra", None) or {})),
        nodes=_freeze_mapping(nodes),
        edges=_freeze_mapping(edges),
        outgoing_edge_ids=_freeze_index(outgoing_edge_ids, nodes),
        incoming_edge_ids=_freeze_index(incoming_edge_ids, nodes),
    )


def _index_nodes(nodes: list[GraphNode]) -> dict[str, GraphNode]:
    indexed: dict[str, GraphNode] = {}
    for node in nodes:
        if node.id in indexed:
            raise DuplicateNodeIdError(f"Duplicate graph node id '{node.id}'.")
        indexed[node.id] = node
    return indexed


def _index_edges(
    edges: list[GraphEdge], nodes: Mapping[str, GraphNode]
) -> tuple[dict[str, GraphEdge], dict[str, list[str]], dict[str, list[str]]]:
    indexed: dict[str, GraphEdge] = {}
    outgoing: dict[str, list[str]] = defaultdict(list)
    incoming: dict[str, list[str]] = defaultdict(list)

    for edge in edges:
        if edge.id in indexed:
            raise DuplicateEdgeIdError(f"Duplicate graph edge id '{edge.id}'.")
        if edge.source not in nodes:
            raise DanglingEdgeReferenceError(
                f"Edge '{edge.id}' references unknown source node '{edge.source}'."
            )
        if edge.target not in nodes:
            raise DanglingEdgeReferenceError(
                f"Edge '{edge.id}' references unknown target node '{edge.target}'."
            )

        indexed[edge.id] = edge
        outgoing[edge.source].append(edge.id)
        incoming[edge.target].append(edge.id)

    return indexed, outgoing, incoming


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


def _freeze_index(index: Mapping[str, list[str]], nodes: Mapping[str, GraphNode]) -> Mapping[str, tuple[str, ...]]:
    frozen = {node_id: tuple(index.get(node_id, ())) for node_id in nodes}
    return MappingProxyType(frozen)
