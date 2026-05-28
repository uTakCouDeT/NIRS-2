"""Graph construction and query helpers."""

from vkr_decision_support.graph.builder import build_graph
from vkr_decision_support.graph.errors import (
    DanglingEdgeReferenceError,
    DuplicateEdgeIdError,
    DuplicateNodeIdError,
    GraphBuildError,
    GraphError,
    GraphLookupError,
    UnknownEdgeError,
    UnknownNodeError,
)
from vkr_decision_support.graph.model import IncidentGraph
from vkr_decision_support.graph.queries import (
    attack_path_edges,
    edges_by_type,
    get_edge,
    get_node,
    has_path,
    incoming_edges,
    incident_edges,
    neighbors,
    nodes_by_type,
    outgoing_edges,
)

__all__ = [
    "DanglingEdgeReferenceError",
    "DuplicateEdgeIdError",
    "DuplicateNodeIdError",
    "GraphBuildError",
    "GraphError",
    "GraphLookupError",
    "IncidentGraph",
    "UnknownEdgeError",
    "UnknownNodeError",
    "attack_path_edges",
    "build_graph",
    "edges_by_type",
    "get_edge",
    "get_node",
    "has_path",
    "incoming_edges",
    "incident_edges",
    "neighbors",
    "nodes_by_type",
    "outgoing_edges",
]
