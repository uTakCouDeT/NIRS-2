import json
from pathlib import Path

import pytest
import yaml

from vkr_decision_support.domain import Scenario
from vkr_decision_support.scenarios import (
    ScenarioValidationError,
    UnsupportedScenarioFormatError,
    load_scenario,
    load_scenario_dict,
)


def _minimal_scenario_dict() -> dict:
    return {
        "schema_version": "1.0",
        "id": "test_minimal",
        "title": "Test minimal scenario",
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
            "edges": [
                {
                    "id": "edge-acct-ivanov-to-host-ws-17",
                    "source": "acct-ivanov",
                    "target": "host-ws-17",
                    "type": "account_logged_into_host",
                    "confidence": 0.8,
                }
            ],
        },
        "initial_belief": {
            "time_step": 0,
            "access_belief": {
                "acct-ivanov": {
                    "no_access": 0.5,
                    "user": 0.45,
                    "privileged": 0.04,
                    "persistent": 0.01,
                }
            },
            "attacker_type_belief": {"credential_thief": 1.0},
            "attacker_goal_belief": {"maintain_access": 1.0},
        },
        "initial_observations": [
            {
                "id": "obs-anomalous-login-001",
                "time_step": 0,
                "type": "anomalous_login",
                "source": "siem",
                "confidence": 0.82,
                "related_nodes": ["acct-ivanov"],
                "related_edges": ["edge-acct-ivanov-to-host-ws-17"],
            }
        ],
        "action_catalogs": {"defender": [], "attacker": []},
        "terminal_conditions": {},
        "expected_behavior": {"qualitative": ["load and validate"]},
    }


def test_loads_valid_yaml_example():
    scenario_path = Path("scenarios/examples/minimal_valid_scenario.yaml")

    scenario = load_scenario(scenario_path)

    assert isinstance(scenario, Scenario)
    assert scenario.id == "example_minimal_valid"


def test_loads_valid_json_scenario(tmp_path):
    scenario_path = tmp_path / "minimal.json"
    scenario_path.write_text(json.dumps(_minimal_scenario_dict()), encoding="utf-8")

    scenario = load_scenario(scenario_path)

    assert isinstance(scenario, Scenario)
    assert scenario.graph.nodes[0].id == "acct-ivanov"


def test_load_scenario_dict_returns_scenario_object():
    scenario = load_scenario_dict(_minimal_scenario_dict())

    assert isinstance(scenario, Scenario)


def test_rejects_unsupported_file_extension(tmp_path):
    scenario_path = tmp_path / "minimal.txt"
    scenario_path.write_text("{}", encoding="utf-8")

    with pytest.raises(UnsupportedScenarioFormatError, match=".txt"):
        load_scenario(scenario_path)


def test_rejects_edge_with_unknown_source_node(tmp_path):
    data = _minimal_scenario_dict()
    data["graph"]["edges"][0]["source"] = "missing-node"
    scenario_path = tmp_path / "bad-edge.yaml"
    scenario_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ScenarioValidationError, match="missing-node"):
        load_scenario(scenario_path)


def test_rejects_duplicate_node_ids():
    data = _minimal_scenario_dict()
    data["graph"]["nodes"].append(
        {
            "id": "acct-ivanov",
            "type": "account",
            "criticality": "low",
            "business_value": 0.1,
        }
    )

    with pytest.raises(ScenarioValidationError, match="Duplicate graph node id 'acct-ivanov'"):
        load_scenario_dict(data)


def test_rejects_invalid_belief_node_reference():
    data = _minimal_scenario_dict()
    data["initial_belief"]["access_belief"]["host-missing"] = {
        "no_access": 0.8,
        "user": 0.2,
        "privileged": 0.0,
        "persistent": 0.0,
    }

    with pytest.raises(ScenarioValidationError, match="host-missing"):
        load_scenario_dict(data)


def test_rejects_action_bundle_with_unknown_action_reference():
    data = _minimal_scenario_dict()
    data["action_catalogs"]["defender"] = [
        {
            "id": "def-collect-artifacts",
            "target_type": "host",
        }
    ]
    data["action_bundles"] = [
        {
            "id": "bundle-def-001",
            "actions": [{"action_id": "def-missing-action", "target": "host-ws-17"}],
        }
    ]

    with pytest.raises(ScenarioValidationError, match="def-missing-action"):
        load_scenario_dict(data)
