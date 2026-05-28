import json
import subprocess
import sys
from pathlib import Path

import pytest

from vkr_decision_support.bundles import BundleGenerationConfig
from vkr_decision_support.scenarios import load_scenario
from vkr_decision_support.runner import ScenarioRunConfig, ScenarioRunError, run_scenario
from vkr_decision_support.safety import SafetyEvaluationConfig

MVP_SCENARIO_DIR = Path("scenarios/mvp")
MVP_SCENARIO_PATHS = sorted(MVP_SCENARIO_DIR.glob("*.yaml"))
S3_SCENARIO_PATH = MVP_SCENARIO_DIR / "s3_suspected_lateral_movement.yaml"
S8_SCENARIO_PATH = MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml"


def test_runner_works_on_all_four_mvp_scenarios():
    results = [run_scenario(path) for path in MVP_SCENARIO_PATHS]

    assert len(results) == 4
    assert {result.scenario_id for result in results} == {
        "S2_anomalous_login_after_phishing",
        "S3_suspected_lateral_movement",
        "S5_confirmed_ioc_on_host",
        "S8_false_positive_overreaction_risk",
    }
    assert all(result.graph_summary["node_count"] > 0 for result in results)
    assert all(result.candidate_counts["defender_total"] > 0 for result in results)


def test_runner_returns_selected_recommendation_when_allowed_bundle_exists():
    result = run_scenario(S3_SCENARIO_PATH)

    assert result.recommendation_result.selected_bundle_id is not None
    assert result.recommendation_result.selected is not None
    assert result.explanation_result.selected_bundle_id == result.recommendation_result.selected_bundle_id
    assert result.recommendation_result.selected.blocked is False
    assert result.recommendation_result.selected.excluded is False


def test_runner_keeps_blocked_and_excluded_options_visible_when_present(tmp_path):
    scenario_path = _blocked_scenario_path(tmp_path)
    result = run_scenario(
        scenario_path,
        config=ScenarioRunConfig(
            bundle_config=BundleGenerationConfig(max_defender_bundle_size=1, max_bundles=20),
            safety_config=SafetyEvaluationConfig(),
        ),
    )

    assert result.recommendation_result.blocked_options
    assert result.recommendation_result.excluded_options
    assert all(option.blocked for option in result.recommendation_result.blocked_options)
    assert any("blocked" in warning or "excluded" in warning for warning in result.warnings)


def test_runner_includes_structured_explanation():
    result = run_scenario(S3_SCENARIO_PATH)

    explanation = result.explanation_result
    assert explanation.selected_bundle_id == result.recommendation_result.selected_bundle_id
    assert explanation.selected_actions
    assert explanation.safety_summary
    assert explanation.loss_summary
    assert explanation.attacker_response_summary


def test_runner_exposes_candidate_and_bundle_counts():
    result = run_scenario(S3_SCENARIO_PATH)

    assert result.candidate_counts["defender_total"] >= result.candidate_counts["defender_applicable"] > 0
    assert result.candidate_counts["attacker_total"] >= result.candidate_counts["attacker_applicable"] > 0
    assert result.bundle_counts["defender_total"] > 0
    assert result.bundle_counts["attacker_total"] > 0


def test_runner_does_not_mutate_loaded_scenario():
    scenario = load_scenario(S3_SCENARIO_PATH)
    before = scenario.model_dump(mode="python")

    _ = run_scenario(S3_SCENARIO_PATH)
    scenario_after = load_scenario(S3_SCENARIO_PATH)

    assert scenario.model_dump(mode="python") == before
    assert scenario_after.model_dump(mode="python") == before


def test_runner_handles_invalid_scenario_path_cleanly(tmp_path):
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(ScenarioRunError) as exc_info:
        run_scenario(missing_path)

    assert exc_info.value.stage in {"load_scenario", "initialize_belief"}
    assert "load_scenario" in str(exc_info.value)


def test_runner_handles_invalid_scenario_structure_cleanly(tmp_path):
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(
        """
schema_version: "1.0"
id: bad
title: Bad
metadata:
  tags: [test]
graph:
  nodes: []
action_catalogs:
  defender: []
  attacker: []
""",
        encoding="utf-8",
    )

    with pytest.raises(ScenarioRunError) as exc_info:
        run_scenario(bad_path)

    assert exc_info.value.stage in {"load_scenario", "initialize_belief"}


def test_cli_script_smoke_test():
    completed = subprocess.run(
        [sys.executable, "scripts/run_mvp_scenario.py", str(S3_SCENARIO_PATH)],
        check=True,
        capture_output=True,
        text=True,
    )

    summary = json.loads(completed.stdout)
    assert summary["status"] == "ok"
    assert summary["scenario_id"] == "S3_suspected_lateral_movement"
    assert summary["selected_defender_bundle"]
    assert "warnings_count" in summary
    assert "unsupported_items_count" in summary


def _blocked_scenario_path(tmp_path: Path) -> Path:
    path = tmp_path / "runner_blocked_scenario.yaml"
    path.write_text(
        """
schema_version: "1.0"
id: runner_blocked_scenario
title: Runner blocked scenario
metadata:
  tags: [test]
  difficulty: low
graph:
  nodes:
    - id: host-a
      type: host
      criticality: medium
      business_value: 0.5
  edges:
    - id: edge-loop
      source: host-a
      target: host-a
      type: host_communicates_with_host
      confidence: 0.9
initial_belief:
  time_step: 0
  access_belief:
    host-a:
      no_access: 0.5
      user: 0.5
      privileged: 0.0
      persistent: 0.0
action_catalogs:
  defender:
    - id: def-block-host
      target_type: host
      parameters:
        blocked: true
        category: containment
  attacker:
    - id: atk-touch-host
      target_type: host
      parameters:
        category: movement
        success_probability: 0.1
""",
        encoding="utf-8",
    )
    return path
