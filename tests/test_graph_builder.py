from pathlib import Path

import pytest

from vkr_decision_support.domain import EdgeType, NodeType, Scenario
from vkr_decision_support.graph import (
    DanglingEdgeReferenceError,
    DuplicateEdgeIdError,
    DuplicateNodeIdError,
    attack_path_edges,
    build_graph,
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
from vkr_decision_support.scenarios import load_scenario

MVP_SCENARIO_DIR = Path("scenarios/mvp")
S2_SCENARIO_PATH = MVP_SCENARIO_DIR / "s2_anomalous_login_after_phishing.yaml"


def _mvp_scenario_paths() -> list[Path]:
    return sorted(MVP_SCENARIO_DIR.glob("*.yaml"))


def _query_scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_graph_queries",
            "title": "Test graph queries",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {
                "nodes": [
                    {
                        "id": "acct-ivanov",
                        "type": "account",
                        "criticality": "medium",
                        "business_value": 0.3,
                    },
                    {
                        "id": "host-ws-17",
                        "type": "host",
                        "criticality": "medium",
                        "business_value": 0.35,
                    },
                    {
                        "id": "seg-user",
                        "type": "segment",
                        "criticality": "low",
                        "business_value": 0.2,
                    },
                    {
                        "id": "svc-finance",
                        "type": "service",
                        "criticality": "critical",
                        "business_value": 1.0,
                    },
                    {
                        "id": "ioc-bad-domain",
                        "type": "ioc",
                        "criticality": "high",
                        "business_value": 0.1,
                    },
                ],
                "edges": [
                    {
                        "id": "edge-acct-host",
                        "source": "acct-ivanov",
                        "target": "host-ws-17",
                        "type": "account_logged_into_host",
                        "confidence": 0.8,
                    },
                    {
                        "id": "edge-host-segment",
                        "source": "host-ws-17",
                        "target": "seg-user",
                        "type": "host_belongs_to_segment",
                        "confidence": 1.0,
                    },
                    {
                        "id": "edge-host-service",
                        "source": "host-ws-17",
                        "target": "svc-finance",
                        "type": "host_supports_service",
                        "confidence": 0.9,
                    },
                    {
                        "id": "edge-host-ioc",
                        "source": "host-ws-17",
                        "target": "ioc-bad-domain",
                        "type": "host_connected_to_ioc",
                        "confidence": 0.7,
                        "parameters": {"base_detection_probability": 0.4},
                    },
                    {
                        "id": "edge-attack-host-service",
                        "source": "host-ws-17",
                        "target": "svc-finance",
                        "type": "possible_attack_transition",
                        "confidence": 0.6,
                        "parameters": {"base_attack_success_probability": 0.35},
                    },
                ],
            },
        }
    )


def _invalid_scenario_with_edges(edges: list[dict[str, object]]) -> Scenario:
    data = {
        "schema_version": "1.0",
        "id": "test_invalid_graph",
        "title": "Test invalid graph",
        "metadata": {"tags": ["test"], "difficulty": "low"},
        "graph": {
            "nodes": [
                {
                    "id": "acct-ivanov",
                    "type": "account",
                    "criticality": "medium",
                    "business_value": 0.3,
                },
                {
                    "id": "host-ws-17",
                    "type": "host",
                    "criticality": "medium",
                    "business_value": 0.35,
                },
            ],
            "edges": edges,
        },
    }
    return Scenario.model_validate(data)


def test_builds_graph_from_s2_mvp_scenario():
    scenario = load_scenario(S2_SCENARIO_PATH)

    graph = build_graph(scenario)

    assert graph.scenario_id == scenario.id
    assert graph.schema_version == scenario.schema_version
    assert graph.node_count == len(scenario.graph.nodes)
    assert graph.edge_count == len(scenario.graph.edges)
    assert graph.get_node(scenario.graph.nodes[0].id).id == scenario.graph.nodes[0].id
    assert graph.get_edge(scenario.graph.edges[0].id).id == scenario.graph.edges[0].id


def test_builds_graphs_from_all_mvp_scenarios():
    for scenario_path in _mvp_scenario_paths():
        scenario = load_scenario(scenario_path)

        graph = build_graph(scenario)

        assert graph.node_ids == tuple(node.id for node in scenario.graph.nodes)
        assert graph.edge_ids == tuple(edge.id for edge in scenario.graph.edges)


def test_graph_query_helpers_return_deterministic_results():
    graph = build_graph(_query_scenario())

    assert get_node(graph, "host-ws-17").type is NodeType.HOST
    assert get_edge(graph, "edge-host-service").type is EdgeType.HOST_SUPPORTS_SERVICE
    assert [node.id for node in nodes_by_type(graph, NodeType.HOST)] == ["host-ws-17"]
    assert [edge.id for edge in edges_by_type(graph, "host_supports_service")] == ["edge-host-service"]
    assert [edge.id for edge in outgoing_edges(graph, "host-ws-17")] == [
        "edge-host-segment",
        "edge-host-service",
        "edge-host-ioc",
        "edge-attack-host-service",
    ]
    assert [edge.id for edge in incoming_edges(graph, "host-ws-17")] == ["edge-acct-host"]
    assert [node.id for node in neighbors(graph, "host-ws-17")] == [
        "seg-user",
        "svc-finance",
        "ioc-bad-domain",
        "acct-ivanov",
    ]
    assert [edge.id for edge in incident_edges(graph, "host-ws-17")] == [
        "edge-host-segment",
        "edge-host-service",
        "edge-host-ioc",
        "edge-attack-host-service",
        "edge-acct-host",
    ]
    assert has_path(graph, "acct-ivanov", "svc-finance")
    assert not has_path(graph, "acct-ivanov", "svc-finance", max_depth=1)
    assert [edge.id for edge in attack_path_edges(graph)] == ["edge-attack-host-service"]


def test_missing_edge_endpoint_is_rejected_by_builder():
    scenario = _invalid_scenario_with_edges(
        [
            {
                "id": "edge-missing-target",
                "source": "acct-ivanov",
                "target": "host-missing",
                "type": "account_logged_into_host",
                "confidence": 0.8,
            }
        ]
    )

    with pytest.raises(DanglingEdgeReferenceError, match="host-missing"):
        build_graph(scenario)


def test_duplicate_node_ids_are_rejected_by_builder():
    scenario = Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_duplicate_nodes",
            "title": "Test duplicate nodes",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {
                "nodes": [
                    {
                        "id": "acct-ivanov",
                        "type": "account",
                        "criticality": "medium",
                        "business_value": 0.3,
                    },
                    {
                        "id": "acct-ivanov",
                        "type": "account",
                        "criticality": "low",
                        "business_value": 0.1,
                    },
                ],
                "edges": [],
            },
        }
    )

    with pytest.raises(DuplicateNodeIdError, match="acct-ivanov"):
        build_graph(scenario)


def test_duplicate_edge_ids_are_rejected_by_builder():
    scenario = _invalid_scenario_with_edges(
        [
            {
                "id": "edge-acct-host",
                "source": "acct-ivanov",
                "target": "host-ws-17",
                "type": "account_logged_into_host",
                "confidence": 0.8,
            },
            {
                "id": "edge-acct-host",
                "source": "acct-ivanov",
                "target": "host-ws-17",
                "type": "account_has_access_to_host",
                "confidence": 0.9,
            },
        ]
    )

    with pytest.raises(DuplicateEdgeIdError, match="edge-acct-host"):
        build_graph(scenario)
