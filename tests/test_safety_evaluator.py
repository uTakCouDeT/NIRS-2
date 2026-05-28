from pathlib import Path

from vkr_decision_support.actions import build_action_catalog
from vkr_decision_support.belief import initialize_belief
from vkr_decision_support.bundles import BundleGenerationConfig, generate_defender_bundles
from vkr_decision_support.candidates import (
    CandidateApplicabilityStatus,
    DefenderActionCandidate,
    generate_defender_candidates,
)
from vkr_decision_support.domain import (
    ActionCosts,
    DefenderAction,
    EdgeType,
    NodeType,
    SafetyPolicy,
    SafetyRule,
    SafetyStatus,
    Scenario,
)
from vkr_decision_support.graph import build_graph
from vkr_decision_support.scenarios import load_scenario
from vkr_decision_support.safety import SafetyEvaluationConfig, SafetyEvaluator

MVP_SCENARIO_DIR = Path("scenarios/mvp")
MVP_SCENARIO_PATHS = [
    MVP_SCENARIO_DIR / "s2_anomalous_login_after_phishing.yaml",
    MVP_SCENARIO_DIR / "s3_suspected_lateral_movement.yaml",
    MVP_SCENARIO_DIR / "s5_confirmed_ioc_on_host.yaml",
    MVP_SCENARIO_DIR / "s8_false_positive_overreaction_risk.yaml",
]


def _scenario_with_actions(actions: list[DefenderAction]) -> Scenario:
    return Scenario.model_validate(
        {
            "schema_version": "1.0",
            "id": "test_safety_evaluator",
            "title": "Test safety evaluator",
            "metadata": {"tags": ["test"], "difficulty": "low"},
            "graph": {
                "nodes": [
                    {
                        "id": "host-ws-17",
                        "type": "host",
                        "criticality": "medium",
                        "business_value": 0.35,
                    },
                    {
                        "id": "host-critical-db",
                        "type": "host",
                        "criticality": "critical",
                        "business_value": 1.0,
                        "attributes": {"tier": "database"},
                    },
                    {
                        "id": "svc-finance",
                        "type": "service",
                        "criticality": "critical",
                        "business_value": 1.0,
                    },
                ],
                "edges": [
                    {
                        "id": "edge-critical-host-service",
                        "source": "host-critical-db",
                        "target": "svc-finance",
                        "type": EdgeType.HOST_SUPPORTS_SERVICE.value,
                        "confidence": 0.95,
                    }
                ],
            },
            "action_catalogs": {
                "defender": [action.model_dump(mode="python") for action in actions],
                "attacker": [],
            },
        }
    )


def _candidate(
    action_id: str,
    *,
    target_id: str = "host-ws-17",
    metadata: dict[str, object] | None = None,
) -> DefenderActionCandidate:
    return DefenderActionCandidate(
        candidate_id=f"{action_id}:{target_id}",
        action_id=action_id,
        target_id=target_id,
        target_type=NodeType.HOST,
        applicability_status=CandidateApplicabilityStatus.APPLICABLE,
        reasons=("test primitive candidate",),
        metadata=metadata or {},
    )


def _context(actions: list[DefenderAction]):
    scenario = _scenario_with_actions(actions)
    graph = build_graph(scenario)
    catalog = build_action_catalog(scenario)
    return graph, catalog


def test_allowed_defender_primitive_candidate_is_allowed_auto():
    action = DefenderAction(id="def-collect-artifacts", target_type=NodeType.HOST)
    graph, catalog = _context([action])

    evaluation = SafetyEvaluator().evaluate_candidate(
        _candidate("def-collect-artifacts"),
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.ALLOWED_AUTO
    assert "No safety rule requires approval" in evaluation.reasons[0]


def test_explicit_requires_approval_action_parameter():
    action = DefenderAction(
        id="def-reset-password",
        target_type=NodeType.HOST,
        parameters={"requires_approval": True},
    )
    graph, catalog = _context([action])

    evaluation = SafetyEvaluator().evaluate_candidate(
        _candidate("def-reset-password"),
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.REQUIRES_APPROVAL
    assert any("requires approval" in reason for reason in evaluation.reasons)


def test_explicit_blocked_candidate_metadata():
    action = DefenderAction(id="def-isolate-host", target_type=NodeType.HOST)
    graph, catalog = _context([action])

    evaluation = SafetyEvaluator().evaluate_candidate(
        _candidate("def-isolate-host", metadata={"blocked": True}),
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.BLOCKED
    assert any("blocks action" in reason for reason in evaluation.reasons)


def test_high_downtime_and_evidence_loss_require_approval_from_config():
    action = DefenderAction(
        id="def-isolate-host",
        target_type=NodeType.HOST,
        costs=ActionCosts(downtime_cost=0.9, evidence_loss_risk=0.8),
    )
    graph, catalog = _context([action])
    evaluator = SafetyEvaluator(
        config=SafetyEvaluationConfig(
            high_downtime_cost_threshold=0.7,
            high_evidence_loss_risk_threshold=0.7,
        )
    )

    evaluation = evaluator.evaluate_candidate(
        _candidate("def-isolate-host"),
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.REQUIRES_APPROVAL
    assert "downtime cost 0.9" in evaluation.reasons[0]
    assert "evidence loss risk 0.8" in evaluation.reasons[1]


def test_policy_rule_blocks_dangerous_action_on_critical_service_host():
    action = DefenderAction(id="def-isolate-host", target_type=NodeType.HOST)
    graph, catalog = _context([action])
    policy = SafetyPolicy(
        id="test_policy",
        rules=[
            SafetyRule(
                id="block_critical_service_host_isolation",
                action_id="def-isolate-host",
                condition={"target_criticality": "critical", "supports_service": True},
                result=SafetyStatus.BLOCKED,
                reason="Isolation of a critical service host is blocked.",
            )
        ],
    )

    evaluation = SafetyEvaluator(policy=policy).evaluate_candidate(
        _candidate("def-isolate-host", target_id="host-critical-db"),
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.BLOCKED
    assert evaluation.reasons == ("Isolation of a critical service host is blocked.",)


def test_bundle_with_all_allowed_primitives_is_allowed_auto():
    actions = [
        DefenderAction(id="def-collect-artifacts", target_type=NodeType.HOST),
        DefenderAction(id="def-increase-monitoring", target_type=NodeType.HOST),
    ]
    graph, catalog = _context(actions)
    candidates = [
        _candidate("def-collect-artifacts"),
        _candidate("def-increase-monitoring"),
    ]
    bundle = generate_defender_bundles(candidates, config=BundleGenerationConfig(max_defender_bundle_size=2)).bundles[-1]

    evaluation = SafetyEvaluator().evaluate_bundle(
        bundle,
        candidates=candidates,
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.ALLOWED_AUTO
    assert [primitive.status for primitive in evaluation.primitive_evaluations] == [
        SafetyStatus.ALLOWED_AUTO,
        SafetyStatus.ALLOWED_AUTO,
    ]


def test_bundle_with_approval_required_primitive_requires_approval():
    actions = [
        DefenderAction(id="def-collect-artifacts", target_type=NodeType.HOST),
        DefenderAction(
            id="def-reset-password",
            target_type=NodeType.HOST,
            parameters={"requires_approval": True},
        ),
    ]
    graph, catalog = _context(actions)
    candidates = [_candidate("def-collect-artifacts"), _candidate("def-reset-password")]
    bundle = generate_defender_bundles(candidates, config=BundleGenerationConfig(max_defender_bundle_size=2)).bundles[-1]

    evaluation = SafetyEvaluator().evaluate_bundle(
        bundle,
        candidates=candidates,
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.REQUIRES_APPROVAL


def test_bundle_with_blocked_primitive_is_blocked():
    actions = [
        DefenderAction(id="def-collect-artifacts", target_type=NodeType.HOST),
        DefenderAction(id="def-isolate-host", target_type=NodeType.HOST),
    ]
    graph, catalog = _context(actions)
    candidates = [
        _candidate("def-collect-artifacts"),
        _candidate("def-isolate-host", metadata={"blocked": True}),
    ]
    bundle = generate_defender_bundles(candidates, config=BundleGenerationConfig(max_defender_bundle_size=2)).bundles[-1]

    evaluation = SafetyEvaluator().evaluate_bundle(
        bundle,
        candidates=candidates,
        catalog=catalog,
        graph=graph,
    )

    assert evaluation.status is SafetyStatus.BLOCKED


def test_policy_reason_ordering_is_deterministic_by_rule_id():
    action = DefenderAction(id="def-isolate-host", target_type=NodeType.HOST)
    graph, catalog = _context([action])
    policy = SafetyPolicy(
        id="ordered_policy",
        rules=[
            SafetyRule(
                id="z_requires_approval",
                action_id="def-isolate-host",
                condition={},
                result=SafetyStatus.REQUIRES_APPROVAL,
                reason="Z rule.",
            ),
            SafetyRule(
                id="a_requires_approval",
                action_id="def-isolate-host",
                condition={},
                result=SafetyStatus.REQUIRES_APPROVAL,
                reason="A rule.",
            ),
        ],
    )
    evaluator = SafetyEvaluator(policy=policy)

    first = evaluator.evaluate_candidate(_candidate("def-isolate-host"), catalog=catalog, graph=graph)
    second = evaluator.evaluate_candidate(_candidate("def-isolate-host"), catalog=catalog, graph=graph)

    assert first.reasons == ("A rule.", "Z rule.")
    assert second.reasons == first.reasons


def test_safety_evaluation_runs_on_mvp_scenarios():
    evaluator = SafetyEvaluator(
        config=SafetyEvaluationConfig(
            high_downtime_cost_threshold=0.7,
            high_evidence_loss_risk_threshold=0.7,
            critical_target_action_statuses={
                "def-isolate-host": SafetyStatus.REQUIRES_APPROVAL,
                "def-restrict-network-access": SafetyStatus.REQUIRES_APPROVAL,
            },
        )
    )

    for scenario_path in MVP_SCENARIO_PATHS:
        scenario = load_scenario(scenario_path)
        graph = build_graph(scenario)
        belief = initialize_belief(scenario)
        catalog = build_action_catalog(scenario)
        candidates = generate_defender_candidates(graph, belief, catalog)

        evaluations = evaluator.evaluate_candidates(candidates, catalog=catalog, graph=graph)

        assert evaluations, scenario.id
        assert [evaluation.candidate_id for evaluation in evaluations] == sorted(
            evaluation.candidate_id for evaluation in evaluations
        )
        assert all(evaluation.status in set(SafetyStatus) for evaluation in evaluations)
        assert all(evaluation.reasons for evaluation in evaluations)

        bundle_result = generate_defender_bundles(
            candidates,
            config=BundleGenerationConfig(max_defender_bundle_size=2, max_bundles=1),
        )
        if bundle_result.bundles:
            bundle_evaluation = evaluator.evaluate_bundle(
                bundle_result.bundles[0],
                candidates=candidates,
                catalog=catalog,
                graph=graph,
            )
            assert bundle_evaluation.status in set(SafetyStatus)
            assert bundle_evaluation.primitive_evaluations
            assert bundle_evaluation.reasons
