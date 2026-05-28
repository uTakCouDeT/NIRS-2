"""Load scenario files into validated Scenario objects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from vkr_decision_support.domain import Scenario
from vkr_decision_support.scenarios.errors import (
    ScenarioLoadError,
    ScenarioValidationError,
    UnsupportedScenarioFormatError,
)
from vkr_decision_support.scenarios.validation import validate_scenario_structure

_SUPPORTED_SUFFIXES = {".yaml", ".yml", ".json"}


def load_scenario(path: str | Path) -> Scenario:
    scenario_path = Path(path)
    suffix = scenario_path.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise UnsupportedScenarioFormatError(
            f"Unsupported scenario format '{suffix}' for {scenario_path}; use .yaml, .yml or .json."
        )

    try:
        text = scenario_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScenarioLoadError(f"Could not read scenario file {scenario_path}: {exc}") from exc

    try:
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ScenarioLoadError(f"Could not parse scenario file {scenario_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ScenarioLoadError(f"Scenario file {scenario_path} must contain a mapping/object at the top level.")

    return load_scenario_dict(data)


def load_scenario_dict(data: dict[str, Any]) -> Scenario:
    try:
        scenario = Scenario.model_validate(data)
    except ValidationError as exc:
        raise ScenarioValidationError(f"Scenario schema validation failed: {exc}") from exc

    validate_scenario_structure(scenario)
    return scenario
