"""Standalone graph query helpers."""

from vkr_decision_support.domain import EdgeType, GraphEdge, GraphNode, NodeType
from vkr_decision_support.graph.model import IncidentGraph


def get_node(graph: IncidentGraph, node_id: str) -> GraphNode:
    return graph.get_node(node_id)


def get_edge(graph: IncidentGraph, edge_id: str) -> GraphEdge:
    return graph.get_edge(edge_id)


def nodes_by_type(graph: IncidentGraph, node_type: NodeType | str) -> tuple[GraphNode, ...]:
    return graph.nodes_by_type(node_type)


def edges_by_type(graph: IncidentGraph, edge_type: EdgeType | str) -> tuple[GraphEdge, ...]:
    return graph.edges_by_type(edge_type)


def outgoing_edges(graph: IncidentGraph, node_id: str) -> tuple[GraphEdge, ...]:
    return graph.outgoing_edges(node_id)


def incoming_edges(graph: IncidentGraph, node_id: str) -> tuple[GraphEdge, ...]:
    return graph.incoming_edges(node_id)


def incident_edges(graph: IncidentGraph, node_id: str) -> tuple[GraphEdge, ...]:
    return graph.incident_edges(node_id)


def neighbors(graph: IncidentGraph, node_id: str) -> tuple[GraphNode, ...]:
    return graph.neighbors(node_id)


def has_path(graph: IncidentGraph, source_id: str, target_id: str, max_depth: int | None = None) -> bool:
    return graph.has_path(source_id, target_id, max_depth=max_depth)


def attack_path_edges(graph: IncidentGraph) -> tuple[GraphEdge, ...]:
    return graph.attack_path_edges()
