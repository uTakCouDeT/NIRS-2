"""In-memory incident graph representation and basic queries."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vkr_decision_support.domain import EdgeType, GraphEdge, GraphNode, NodeType
from vkr_decision_support.graph.errors import UnknownEdgeError, UnknownNodeError


@dataclass(frozen=True, slots=True)
class IncidentGraph:
    """Deterministic indexes over a validated scenario graph."""

    scenario_id: str
    schema_version: str
    scenario_title: str
    scenario_description: str | None
    scenario_metadata: Mapping[str, Any]
    scenario_extra: Mapping[str, Any] = field(default_factory=dict)
    nodes: Mapping[str, GraphNode] = field(default_factory=dict)
    edges: Mapping[str, GraphEdge] = field(default_factory=dict)
    outgoing_edge_ids: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    incoming_edge_ids: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def nodes_by_id(self) -> Mapping[str, GraphNode]:
        return self.nodes

    @property
    def edges_by_id(self) -> Mapping[str, GraphEdge]:
        return self.edges

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(self.nodes)

    @property
    def edge_ids(self) -> tuple[str, ...]:
        return tuple(self.edges)

    def get_node(self, node_id: str) -> GraphNode:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise UnknownNodeError(f"Unknown graph node '{node_id}'.") from exc

    def get_edge(self, edge_id: str) -> GraphEdge:
        try:
            return self.edges[edge_id]
        except KeyError as exc:
            raise UnknownEdgeError(f"Unknown graph edge '{edge_id}'.") from exc

    def nodes_by_type(self, node_type: NodeType | str) -> tuple[GraphNode, ...]:
        expected_type = NodeType(node_type)
        return tuple(node for node in self.nodes.values() if node.type == expected_type)

    def edges_by_type(self, edge_type: EdgeType | str) -> tuple[GraphEdge, ...]:
        expected_type = EdgeType(edge_type)
        return tuple(edge for edge in self.edges.values() if edge.type == expected_type)

    def outgoing_edges(self, node_id: str) -> tuple[GraphEdge, ...]:
        self.get_node(node_id)
        return tuple(self.edges[edge_id] for edge_id in self.outgoing_edge_ids.get(node_id, ()))

    def incoming_edges(self, node_id: str) -> tuple[GraphEdge, ...]:
        self.get_node(node_id)
        return tuple(self.edges[edge_id] for edge_id in self.incoming_edge_ids.get(node_id, ()))

    def incident_edges(self, node_id: str) -> tuple[GraphEdge, ...]:
        edge_ids: list[str] = []
        seen: set[str] = set()
        for edge in (*self.outgoing_edges(node_id), *self.incoming_edges(node_id)):
            if edge.id not in seen:
                edge_ids.append(edge.id)
                seen.add(edge.id)
        return tuple(self.edges[edge_id] for edge_id in edge_ids)

    def neighbors(self, node_id: str) -> tuple[GraphNode, ...]:
        neighbor_ids: list[str] = []
        seen: set[str] = set()

        for edge in self.outgoing_edges(node_id):
            if edge.target not in seen:
                neighbor_ids.append(edge.target)
                seen.add(edge.target)

        for edge in self.incoming_edges(node_id):
            if edge.source not in seen:
                neighbor_ids.append(edge.source)
                seen.add(edge.source)

        return tuple(self.nodes[neighbor_id] for neighbor_id in neighbor_ids)

    def has_path(self, source_id: str, target_id: str, max_depth: int | None = None) -> bool:
        self.get_node(source_id)
        self.get_node(target_id)
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative when provided")
        if source_id == target_id:
            return True

        visited = {source_id}
        queue: deque[tuple[str, int]] = deque([(source_id, 0)])
        while queue:
            current_id, depth = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue

            for neighbor_id in self._traversable_neighbor_ids(current_id):
                if neighbor_id == target_id:
                    return True
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    queue.append((neighbor_id, depth + 1))

        return False

    def attack_path_edges(self) -> tuple[GraphEdge, ...]:
        attack_transition_tag = EdgeType.POSSIBLE_ATTACK_TRANSITION.value
        return tuple(
            edge
            for edge in self.edges.values()
            if edge.type == EdgeType.POSSIBLE_ATTACK_TRANSITION or attack_transition_tag in edge.tags
        )

    def _traversable_neighbor_ids(self, node_id: str) -> tuple[str, ...]:
        neighbor_ids: list[str] = []

        for edge in self.outgoing_edges(node_id):
            neighbor_ids.append(edge.target)

        for edge in self.incoming_edges(node_id):
            if not edge.directed:
                neighbor_ids.append(edge.source)

        return tuple(neighbor_ids)
