"""Run one MVP scenario and print a concise structured summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _ensure_src_importable() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


_ensure_src_importable()

from vkr_decision_support.runner import ScenarioRunError, run_scenario  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one VKR MVP scenario.")
    parser.add_argument("scenario_path", help="Path to a .yaml, .yml or .json scenario file.")
    args = parser.parse_args(argv)

    try:
        result = run_scenario(args.scenario_path)
    except ScenarioRunError as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "stage": exc.stage,
                    "message": str(exc),
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(_summary(result), ensure_ascii=True, sort_keys=True))
    return 0


def _summary(result) -> dict[str, object]:
    selected = result.recommendation_result.selected
    selected_attacker_responses = tuple(result.explanation_result.attacker_response_summary)
    return {
        "status": "ok",
        "scenario_id": result.scenario_id,
        "selected_recommendation": result.recommendation_result.selected_bundle_id,
        "selected_defender_bundle": selected.bundle_id if selected is not None else None,
        "safety_status": selected.safety_status.value if selected is not None else None,
        "expected_loss": selected.expected_loss if selected is not None else None,
        "worst_case_loss": selected.worst_case_loss if selected is not None else None,
        "top_attacker_responses": [
            {
                "attacker_bundle_id": item["attacker_bundle_id"],
                "response_probability": item["response_probability"],
                "defender_loss": item["defender_loss"],
            }
            for item in selected_attacker_responses
        ],
        "warnings_count": len(result.warnings),
        "unsupported_items_count": len(result.unsupported_items),
    }


if __name__ == "__main__":
    raise SystemExit(main())
