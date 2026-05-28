from pathlib import Path

import pytest

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import (
    AttackerActionBundleCandidate,
    BundleGenerationConfig,
    generate_attacker_bundles,
    generate_defender_bundles,
)
from vkr_decision_support.candidates import generate_attacker_candidates, generate_defender_candidates
from vkr_decision_support.domain import Actor
from vkr_decision_support.evaluation import (
    AttackerResponseConfig,
    AttackerResponseMode,
    AttackerUtilityEstimate,
    EvaluationConfig,
    UnsupportedComponent,
    evaluate_attacker_response,
    evaluate_attacker_utility,
)
from vkr_decision_support.game import evaluate_transition
from vkr_decision_support.graph import build_graph
from vkr_decision_support.scenarios import load_scenario

S3_SCENARIO_PATH = Path("scenarios/mvp/s3_suspected_lateral_movement.yaml")


def _bundle(bundle_id: str, *, proxy: float | None = None) -> AttackerActionBundleCandidate:
    metadata = {}
    if proxy is not None:
        metadata["proxy_utility"] = proxy
    return AttackerActionBundleCandidate(
        bundle_id=bundle_id,
        actor=Actor.ATTACKER,
        candidate_ids=(f"{bundle_id}:candidate",),
        action_ids=(f"{bundle_id}:action",),
        target_ids=("host-target",),
        size=1,
        total_cost=0.0,
        metadata=metadata,
    )


def _utility(bundle_id: str, value: float, *, unsupported: bool = False) -> AttackerUtilityEstimate:
    unsupported_components = ()
    if unsupported:
        unsupported_components = (
            UnsupportedComponent(
                evaluator="attacker_utility",
                component="stealth_value",
                reason="unsupported_component: stealth_value is not implemented",
            ),
        )
    return AttackerUtilityEstimate(
        defender_bundle_id="D:test",
        attacker_bundle_id=bundle_id,
        total_utility=value,
        components=(),
        unsupported_components=unsupported_components,
    )


def _probabilities(result):
    return {response.bundle_id: response.probability for response in result.responses}


def test_uniform_probabilities_sum_to_one_for_applicable_bundles():
    bundles = [_bundle("A:1"), _bundle("A:2"), _bundle("A:3")]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        config=AttackerResponseConfig(mode=AttackerResponseMode.UNIFORM),
    )

    assert sum(response.probability for response in result.responses) == pytest.approx(1.0)
    assert all(response.probability == pytest.approx(1 / 3) for response in result.responses)


def test_worst_case_selects_highest_utility_bundle():
    bundles = [_bundle("A:low"), _bundle("A:high"), _bundle("A:mid")]
    utilities = [
        _utility("A:low", 0.1),
        _utility("A:high", 0.9),
        _utility("A:mid", 0.4),
    ]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="worst_case"),
    )

    assert result.selected_bundle_id == "A:high"
    assert _probabilities(result)["A:high"] == pytest.approx(1.0)
    assert result.responses[0].bundle_id == "A:high"


def test_bounded_rational_softmax_prefers_higher_utility():
    bundles = [_bundle("A:low"), _bundle("A:high")]
    utilities = [_utility("A:low", 0.0), _utility("A:high", 2.0)]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="bounded_rational", rationality_lambda=2.0),
    )

    probabilities = _probabilities(result)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert probabilities["A:high"] > probabilities["A:low"]


def test_bounded_rational_lambda_zero_behaves_like_uniform():
    bundles = [_bundle("A:low"), _bundle("A:high")]
    utilities = [_utility("A:low", -4.0), _utility("A:high", 4.0)]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="bounded_rational", rationality_lambda=0.0),
    )

    assert _probabilities(result) == {"A:high": pytest.approx(0.5), "A:low": pytest.approx(0.5)}


def test_equal_utilities_produce_equal_probabilities():
    bundles = [_bundle("A:1"), _bundle("A:2")]
    utilities = [_utility("A:1", 1.0), _utility("A:2", 1.0)]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="bounded_rational", rationality_lambda=10.0),
    )

    assert _probabilities(result) == {"A:1": pytest.approx(0.5), "A:2": pytest.approx(0.5)}


def test_empty_attacker_bundle_list_is_reported_explicitly():
    result = evaluate_attacker_response(attacker_bundles=())

    assert result.responses == ()
    assert result.selected_bundle_id is None
    assert "no applicable attacker bundles were provided" in result.warnings


def test_missing_utility_falls_back_to_uniform_in_bounded_rational_mode():
    bundles = [_bundle("A:1"), _bundle("A:2")]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        config=AttackerResponseConfig(mode="bounded_rational"),
    )

    assert _probabilities(result) == {"A:1": pytest.approx(0.5), "A:2": pytest.approx(0.5)}
    assert any("uniform fallback" in warning for warning in result.warnings)


def test_worst_case_can_use_configured_proxy_when_utility_is_unavailable():
    bundles = [_bundle("A:low", proxy=0.1), _bundle("A:high", proxy=0.8)]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        config=AttackerResponseConfig(
            mode="worst_case",
            proxy_utility_metadata_key="proxy_utility",
        ),
    )

    assert result.selected_bundle_id == "A:high"
    assert _probabilities(result)["A:high"] == pytest.approx(1.0)


def test_unsupported_utility_components_are_surfaced_in_response_and_warnings():
    bundles = [_bundle("A:unsupported")]
    utilities = [_utility("A:unsupported", 0.2, unsupported=True)]

    result = evaluate_attacker_response(
        attacker_bundles=bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="bounded_rational"),
    )

    assert result.responses[0].unsupported_components[0].component == "stealth_value"
    assert any("unsupported utility component" in warning for warning in result.warnings)
    assert any("unsupported components" in reason for reason in result.responses[0].reasons)


def test_attacker_response_evaluation_is_deterministic():
    bundles = [_bundle("A:low"), _bundle("A:high")]
    utilities = [_utility("A:low", 0.0), _utility("A:high", 2.0)]
    kwargs = {
        "attacker_bundles": bundles,
        "utility_estimates": utilities,
        "config": AttackerResponseConfig(mode="bounded_rational", rationality_lambda=2.0),
    }

    assert evaluate_attacker_response(**kwargs) == evaluate_attacker_response(**kwargs)


def test_attacker_response_does_not_mutate_inputs():
    bundles = [_bundle("A:low"), _bundle("A:high")]
    utilities = [_utility("A:low", 0.0), _utility("A:high", 2.0)]
    bundle_snapshot = [(bundle.bundle_id, dict(bundle.metadata)) for bundle in bundles]
    utility_snapshot = [
        (utility.attacker_bundle_id, utility.total_utility, utility.unsupported_components)
        for utility in utilities
    ]

    _ = evaluate_attacker_response(
        attacker_bundles=bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="bounded_rational", rationality_lambda=2.0),
    )

    assert [(bundle.bundle_id, dict(bundle.metadata)) for bundle in bundles] == bundle_snapshot
    assert [
        (utility.attacker_bundle_id, utility.total_utility, utility.unsupported_components)
        for utility in utilities
    ] == utility_snapshot


def test_attacker_response_runs_for_mvp_scenario_after_transition_and_utility():
    scenario = load_scenario(S3_SCENARIO_PATH)
    graph = build_graph(scenario)
    belief = initialize_belief(scenario)
    graph_snapshot = (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
    )
    belief_snapshot = belief.model_dump(mode="python")
    catalog = build_action_catalog(scenario)
    defender_candidates = generate_defender_candidates(graph, belief, catalog)
    attacker_candidates = generate_attacker_candidates(graph, belief, catalog)
    defender_bundle = generate_defender_bundles(
        defender_candidates,
        config=BundleGenerationConfig(max_defender_bundle_size=1, max_bundles=1),
    ).bundles[0]
    attacker_bundles = generate_attacker_bundles(
        attacker_candidates,
        config=BundleGenerationConfig(max_attacker_bundle_size=1, max_bundles=3),
    ).bundles
    utilities = []
    for attacker_bundle in attacker_bundles:
        transition_result = evaluate_transition(
            graph=graph,
            belief=belief,
            catalog=catalog,
            defender_bundle=defender_bundle,
            attacker_bundle=attacker_bundle,
            defender_candidates=defender_candidates,
            attacker_candidates=attacker_candidates,
        )
        utilities.append(
            evaluate_attacker_utility(
                graph=graph,
                belief=belief,
                defender_bundle=defender_bundle,
                attacker_bundle=attacker_bundle,
                transition_result=transition_result,
                config=EvaluationConfig(default_progress_to_goal=0.0),
            )
        )

    result = evaluate_attacker_response(
        attacker_bundles=attacker_bundles,
        utility_estimates=utilities,
        config=AttackerResponseConfig(mode="bounded_rational", rationality_lambda=1.5),
    )

    assert result.responses
    assert sum(response.probability for response in result.responses) == pytest.approx(1.0)
    assert graph_snapshot == (
        graph.node_ids,
        graph.edge_ids,
        tuple((node_id, node.model_dump(mode="python")) for node_id, node in graph.nodes.items()),
    )
    assert belief.model_dump(mode="python") == belief_snapshot
