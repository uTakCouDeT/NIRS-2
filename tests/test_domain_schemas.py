import pytest
from pydantic import ValidationError

from vkr_decision_support.domain import (
    AccessLevelDistribution,
    ActionBundle,
    ActionCosts,
    ActionEffect,
    ActionEffectType,
    Actor,
    AttackerAction,
    BeliefState,
    Criticality,
    DefenderAction,
    EdgeType,
    GraphEdge,
    GraphNode,
    IocBelief,
    NodeType,
    Observation,
    ObservationType,
    Scenario,
    ScenarioGraph,
    ScenarioMetadata,
)


def test_domain_package_imports():
    import vkr_decision_support.domain as domain

    assert domain.GraphNode
    assert domain.BeliefState


def test_valid_graph_node():
    node = GraphNode(
        id="host-ws-17",
        type=NodeType.HOST,
        display_name="Workstation 17",
        criticality=Criticality.MEDIUM,
        business_value=0.35,
        attributes={"os": "windows"},
        tags=["workstation"],
    )

    assert node.id == "host-ws-17"
    assert node.attributes["os"] == "windows"


def test_invalid_probability_on_graph_edge():
    with pytest.raises(ValidationError):
        GraphEdge(
            id="edge-host-ws-17-to-host-app-04",
            source="host-ws-17",
            target="host-app-04",
            type=EdgeType.HOST_COMMUNICATES_WITH_HOST,
            confidence=0.8,
            parameters={"base_attack_success_probability": 1.2},
        )


def test_valid_access_level_distribution():
    distribution = AccessLevelDistribution(
        no_access=0.45,
        user=0.45,
        privileged=0.08,
        persistent=0.02,
    )

    assert distribution.p_compromised == pytest.approx(0.55)


def test_invalid_access_level_distribution_sum():
    with pytest.raises(ValidationError):
        AccessLevelDistribution(
            no_access=0.40,
            user=0.40,
            privileged=0.10,
            persistent=0.20,
        )


def test_valid_belief_state():
    belief = BeliefState(
        time_step=0,
        access_belief={
            "host-ws-17": AccessLevelDistribution(
                no_access=0.45,
                user=0.45,
                privileged=0.08,
                persistent=0.02,
            )
        },
        attacker_type_belief={
            "credential_thief": 0.6,
            "stealthy_intruder": 0.4,
        },
        attacker_goal_belief={
            "reach_critical_service": 0.7,
            "maintain_access": 0.3,
        },
        ioc_belief={"ioc-bad-domain": IocBelief(malicious_probability=0.8)},
    )

    assert belief.access_belief["host-ws-17"].p_compromised == pytest.approx(0.55)
    assert belief.ioc_belief["ioc-bad-domain"].malicious_probability == 0.8


def test_valid_defender_action():
    action = DefenderAction(
        id="def-collect-artifacts",
        name="Collect artifacts",
        target_type=NodeType.HOST,
        costs=ActionCosts(resource_cost=1.0, evidence_loss_risk=0.05),
        effects=[
            ActionEffect(
                type=ActionEffectType.OBSERVATION_EFFECT,
                parameters={"evidence_confidence": 0.7},
            )
        ],
    )

    assert action.actor is Actor.DEFENDER
    assert action.total_cost == pytest.approx(1.0)


def test_valid_attacker_action():
    action = AttackerAction(
        id="atk-move-laterally",
        name="Move laterally",
        target_type=NodeType.HOST,
        costs=ActionCosts(resource_cost=0.5),
        parameters={"success_probability": 0.45},
    )

    assert action.actor is Actor.ATTACKER
    assert action.parameters["success_probability"] == 0.45


def test_valid_action_bundle():
    collect = DefenderAction(
        id="def-collect-artifacts",
        target_type=NodeType.HOST,
        costs=ActionCosts(resource_cost=1.0),
    )
    monitor = DefenderAction(
        id="def-increase-monitoring",
        target_type=NodeType.HOST,
        costs=ActionCosts(resource_cost=0.5),
    )

    bundle = ActionBundle(
        id="bundle-def-001",
        actor=Actor.DEFENDER,
        actions=[collect, monitor],
        metadata={"category": "investigation"},
    )

    assert bundle.total_cost == pytest.approx(1.5)


def test_valid_minimal_scenario():
    scenario = Scenario(
        id="S2_anomalous_login_after_phishing",
        title="Anomalous login after phishing",
        metadata=ScenarioMetadata(tags=["credential_compromise"]),
        graph=ScenarioGraph(
            nodes=[
                GraphNode(
                    id="acct-ivanov",
                    type=NodeType.ACCOUNT,
                    criticality=Criticality.MEDIUM,
                    business_value=0.3,
                )
            ]
        ),
        initial_observations=[
            Observation(
                id="obs-anomalous-login-001",
                time_step=0,
                type=ObservationType.ANOMALOUS_LOGIN,
                source="siem",
                confidence=0.82,
                related_nodes=["acct-ivanov"],
            )
        ],
    )

    assert scenario.schema_version == "1.0"
    assert scenario.graph.nodes[0].id == "acct-ivanov"


def test_complex_object_serialization_round_trip():
    scenario = Scenario(
        id="S3_suspected_lateral_movement",
        title="Suspected lateral movement",
        metadata=ScenarioMetadata(tags=["lateral_movement"], difficulty="medium"),
        graph=ScenarioGraph(
            nodes=[
                GraphNode(
                    id="host-ws-17",
                    type=NodeType.HOST,
                    criticality=Criticality.MEDIUM,
                    business_value=0.35,
                ),
                GraphNode(
                    id="host-app-04",
                    type=NodeType.HOST,
                    criticality=Criticality.HIGH,
                    business_value=0.8,
                ),
            ],
            edges=[
                GraphEdge(
                    id="edge-host-ws-17-to-host-app-04",
                    source="host-ws-17",
                    target="host-app-04",
                    type=EdgeType.HOST_COMMUNICATES_WITH_HOST,
                    confidence=0.8,
                    parameters={"base_detection_probability": 0.25},
                )
            ],
        ),
        initial_belief=BeliefState(
            time_step=0,
            access_belief={
                "host-ws-17": AccessLevelDistribution(
                    no_access=0.5,
                    user=0.4,
                    privileged=0.08,
                    persistent=0.02,
                )
            },
            attacker_type_belief={"credential_thief": 1.0},
            attacker_goal_belief={"reach_critical_service": 1.0},
        ),
    )

    restored = Scenario.model_validate_json(scenario.model_dump_json())

    assert restored == scenario
    assert restored.initial_belief is not None
    assert restored.initial_belief.access_belief["host-ws-17"].p_compromised == pytest.approx(0.5)
