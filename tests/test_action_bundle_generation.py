from pathlib import Path

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import (
    BundleGenerationConfig,
    filter_bundles_by_actor,
    filter_bundles_by_target,
    generate_attacker_bundles,
    generate_defender_bundles,
    sort_bundles_by_total_cost,
)
from vkr_decision_support.candidates import (
    AttackerActionCandidate,
    CandidateApplicabilityStatus,
    DefenderCandidateGenerationConfig,
    DefenderActionCandidate,
    generate_attacker_candidates,
    generate_defender_candidates,
)
from vkr_decision_support.domain import Actor, NodeType
from vkr_decision_support.graph import build_graph
from vkr_decision_support.scenarios import load_scenario

MVP_SCENARIO_DIR = Path("scenarios/mvp")
S2_SCENARIO_PATH = MVP_SCENARIO_DIR / "s2_anomalous_login_after_phishing.yaml"
S3_SCENARIO_PATH = MVP_SCENARIO_DIR / "s3_suspected_lateral_movement.yaml"
S8_SCENARIO_PATH = MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml"


def _candidate_context(scenario_path: Path):
    scenario = load_scenario(scenario_path)
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    catalog = build_action_catalog(scenario)
    return graph, belief, catalog


def _defender_candidate(
    candidate_id: str,
    *,
    action_id: str | None = None,
    target_id: str | None = None,
    status: CandidateApplicabilityStatus = CandidateApplicabilityStatus.APPLICABLE,
    cost: float = 1.0,
    category: str | None = None,
    metadata: dict[str, object] | None = None,
) -> DefenderActionCandidate:
    candidate_metadata = {"total_cost": cost, "action_category": category}
    if metadata:
        candidate_metadata.update(metadata)
    return DefenderActionCandidate(
        candidate_id=candidate_id,
        action_id=action_id or candidate_id,
        target_id=target_id or f"target-{candidate_id}",
        target_type=NodeType.HOST,
        applicability_status=status,
        reasons=("test primitive",),
        metadata=candidate_metadata,
    )


def _attacker_candidate(
    candidate_id: str,
    *,
    action_id: str | None = None,
    target_id: str | None = None,
    status: CandidateApplicabilityStatus = CandidateApplicabilityStatus.APPLICABLE,
    cost: float = 1.0,
) -> AttackerActionCandidate:
    return AttackerActionCandidate(
        candidate_id=candidate_id,
        action_id=action_id or candidate_id,
        target_id=target_id or f"target-{candidate_id}",
        target_type=NodeType.HOST,
        applicability_status=status,
        reasons=("test primitive",),
        metadata={"total_cost": cost},
    )


def test_generates_defender_bundles_from_mvp_candidates():
    graph, belief, catalog = _candidate_context(S2_SCENARIO_PATH)
    candidates = generate_defender_candidates(graph, belief, catalog)

    result = generate_defender_bundles(
        candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=2, max_bundles=20),
    )

    assert result.actor is Actor.DEFENDER
    assert result.bundles
    assert all(bundle.size <= 2 for bundle in result.bundles)
    assert all(bundle.actor is Actor.DEFENDER for bundle in result.bundles)
    assert all(bundle.candidate_ids for bundle in result.bundles)


def test_generates_attacker_bundles_from_mvp_candidates():
    graph, belief, catalog = _candidate_context(S3_SCENARIO_PATH)
    candidates = generate_attacker_candidates(graph, belief, catalog)

    result = generate_attacker_bundles(
        candidates,
        config=BundleGenerationConfig(max_attacker_bundle_size=2, max_bundles=20),
    )

    assert result.actor is Actor.ATTACKER
    assert result.bundles
    assert all(bundle.size <= 2 for bundle in result.bundles)
    assert all(bundle.actor is Actor.ATTACKER for bundle in result.bundles)


def test_bundle_size_limits_are_respected():
    candidates = [
        _defender_candidate("def-a"),
        _defender_candidate("def-b"),
        _defender_candidate("def-c"),
    ]

    result = generate_defender_bundles(
        candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=2),
    )

    assert all(bundle.size <= 2 for bundle in result.bundles)
    assert {bundle.size for bundle in result.bundles} == {1, 2}
    assert len(result.bundles) == 6


def test_budget_filtering_uses_candidate_cost_metadata():
    candidates = [
        _defender_candidate("def-a", cost=1.0),
        _defender_candidate("def-b", cost=2.0),
        _defender_candidate("def-c", cost=3.0),
    ]

    result = generate_defender_bundles(
        candidates,
        config=BundleGenerationConfig(
            max_defender_bundle_size=2,
            max_defender_total_cost=3.0,
        ),
    )

    assert all(bundle.total_cost <= 3.0 for bundle in result.bundles)
    assert ("def-a", "def-b") in {bundle.candidate_ids for bundle in result.bundles}
    assert ("def-b", "def-c") not in {bundle.candidate_ids for bundle in result.bundles}
    assert any(skip.reason == "bundle total cost exceeds configured budget" for skip in result.skipped)


def test_skipped_primitive_candidates_are_not_bundled():
    candidates = [
        _defender_candidate("def-good"),
        _defender_candidate(
            "def-skipped",
            status=CandidateApplicabilityStatus.SKIPPED_UNSUPPORTED_CONDITION,
        ),
    ]

    result = generate_defender_bundles(candidates)

    assert all("def-skipped" not in bundle.candidate_ids for bundle in result.bundles)
    assert any(skip.candidate_ids == ("def-skipped",) for skip in result.skipped)


def test_duplicate_primitives_and_duplicate_actions_are_filtered():
    candidates = [
        _defender_candidate("def-a", action_id="def-a"),
        _defender_candidate("def-a", action_id="def-a"),
        _defender_candidate("def-b-1", action_id="def-b", target_id="host-1"),
        _defender_candidate("def-b-2", action_id="def-b", target_id="host-2"),
    ]

    result = generate_defender_bundles(
        candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=2),
    )

    assert all(len(bundle.candidate_ids) == len(set(bundle.candidate_ids)) for bundle in result.bundles)
    assert all(len(bundle.action_ids) == len(set(bundle.action_ids)) for bundle in result.bundles)
    assert any(skip.reason == "duplicate primitive candidate skipped before bundling" for skip in result.skipped)
    assert any(skip.reason == "duplicate action in bundle" for skip in result.skipped)


def test_metadata_declared_conflicts_are_filtered_without_new_dsl():
    candidates = [
        _defender_candidate(
            "def-a",
            action_id="def-a",
            metadata={"incompatible_action_ids": ["def-b"]},
        ),
        _defender_candidate("def-b", action_id="def-b"),
    ]

    result = generate_defender_bundles(
        candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=2),
    )

    assert ("def-a", "def-b") not in {bundle.candidate_ids for bundle in result.bundles}
    assert any("incompatible action ids" in skip.reason for skip in result.skipped)


def test_bundle_output_order_is_deterministic():
    candidates = [
        _attacker_candidate("atk-c"),
        _attacker_candidate("atk-a"),
        _attacker_candidate("atk-b"),
    ]
    config = BundleGenerationConfig(max_attacker_bundle_size=2)

    first = generate_attacker_bundles(candidates, config=config)
    second = generate_attacker_bundles(list(reversed(candidates)), config=config)

    assert [bundle.bundle_id for bundle in first.bundles] == [bundle.bundle_id for bundle in second.bundles]


def test_s8_filtered_primitives_do_not_enter_large_false_positive_bundles():
    graph, belief, catalog = _candidate_context(S8_SCENARIO_PATH)
    candidates = generate_defender_candidates(
        graph,
        belief,
        catalog,
        config=DefenderCandidateGenerationConfig(min_compromise_probability=0.9),
    )
    not_applicable_ids = {
        candidate.candidate_id
        for candidate in candidates
        if candidate.applicability_status is not CandidateApplicabilityStatus.APPLICABLE
    }

    result = generate_defender_bundles(
        candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=3),
    )

    assert not_applicable_ids
    assert all(
        not not_applicable_ids.intersection(bundle.candidate_ids)
        for bundle in result.bundles
    )


def test_bundle_query_helpers_filter_and_sort():
    candidates = [
        _defender_candidate("def-a", target_id="host-a", cost=3.0),
        _defender_candidate("def-b", target_id="host-b", cost=1.0),
    ]
    result = generate_defender_bundles(candidates)

    assert filter_bundles_by_actor(result.bundles, "defender") == result.bundles
    assert filter_bundles_by_target(result.bundles, "host-a")
    assert sort_bundles_by_total_cost(result.bundles)[0].total_cost == 1.0
