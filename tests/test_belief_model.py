from pathlib import Path

import pytest

from vkr_decision_support.belief import (
    BeliefUpdateStatus,
    InvalidDistributionError,
    InvalidProbabilityError,
    access_probability,
    attacker_goal_probability,
    attacker_type_probability,
    compromised_probability,
    initialize_belief,
    most_likely_access_level,
    update_belief_with_observation,
    validate_access_distribution,
)
from vkr_decision_support.domain import AccessLevel, AccessLevelDistribution, BeliefState, Observation
from vkr_decision_support.scenarios import load_scenario

S2_SCENARIO_PATH = Path("scenarios/mvp/s2_anomalous_login_after_phishing.yaml")


def _belief() -> BeliefState:
    return BeliefState(
        time_step=0,
        access_belief={
            "acct-ivanov": AccessLevelDistribution(
                no_access=0.9,
                user=0.08,
                privileged=0.02,
                persistent=0.0,
            )
        },
        attacker_type_belief={"credential_thief": 0.7, "stealthy_intruder": 0.3},
        attacker_goal_belief={"maintain_access": 0.25, "reach_critical_service": 0.75},
    )


def _observation(*, likelihood_profile: str | None = None) -> Observation:
    return Observation(
        id="obs-anomalous-login-001",
        time_step=0,
        type="anomalous_login",
        source="siem",
        confidence=1.0,
        likelihood_profile=likelihood_profile,
        related_nodes=["acct-ivanov"],
    )


def test_initializes_belief_from_mvp_scenario():
    scenario = load_scenario(S2_SCENARIO_PATH)

    belief = initialize_belief(scenario)

    assert scenario.initial_belief is not None
    assert belief == scenario.initial_belief
    assert belief.access_belief


def test_validates_access_distribution_from_mapping():
    distribution = validate_access_distribution(
        {
            "no_access": 0.4,
            "user": 0.4,
            "privileged": 0.15,
            "persistent": 0.05,
        }
    )

    assert distribution.p_compromised == pytest.approx(0.6)


def test_rejects_invalid_access_distribution_sum():
    with pytest.raises(InvalidDistributionError, match="sum to 1.0"):
        validate_access_distribution(
            {
                "no_access": 0.4,
                "user": 0.4,
                "privileged": 0.1,
                "persistent": 0.2,
            }
        )


def test_rejects_invalid_probability_outside_range():
    with pytest.raises(InvalidProbabilityError, match="within"):
        validate_access_distribution(
            {
                "no_access": 1.1,
                "user": 0.0,
                "privileged": 0.0,
                "persistent": -0.1,
            }
        )


def test_access_and_compromised_probability_helpers():
    belief = _belief()

    assert access_probability(belief, "acct-ivanov", AccessLevel.USER) == pytest.approx(0.08)
    assert compromised_probability(belief, "acct-ivanov") == pytest.approx(0.1)


def test_most_likely_access_level():
    assert most_likely_access_level(_belief(), "acct-ivanov") is AccessLevel.NO_ACCESS


def test_attacker_type_and_goal_helpers():
    belief = _belief()

    assert attacker_type_probability(belief, "credential_thief") == pytest.approx(0.7)
    assert attacker_goal_probability(belief, "reach_critical_service") == pytest.approx(0.75)
    assert attacker_type_probability(belief, "unknown_type") == pytest.approx(0.0)


def test_unsupported_observation_update_does_not_invent_parameters():
    belief = _belief()

    result = update_belief_with_observation(belief, _observation())

    assert result.status is BeliefUpdateStatus.UNSUPPORTED
    assert result.belief == belief
    assert "likelihood_profile" in result.reason


def test_simple_likelihood_update_for_node_compromised_condition():
    belief = _belief()
    observation = _observation(likelihood_profile="anomalous_login_account_compromise")

    result = update_belief_with_observation(
        belief,
        observation,
        likelihoods={
            "anomalous_login_account_compromise": {
                "condition": "node_compromised",
                "p_observation_given_true": 0.8,
                "p_observation_given_false": 0.2,
            }
        },
    )

    assert result.status is BeliefUpdateStatus.UPDATED
    assert result.updated_node_id == "acct-ivanov"
    assert result.prior_compromised_probability == pytest.approx(0.1)
    assert result.posterior_compromised_probability == pytest.approx(0.3076923077)
    assert compromised_probability(result.belief, "acct-ivanov") == pytest.approx(0.3076923077)
    assert result.belief.access_belief["acct-ivanov"].no_access == pytest.approx(0.6923076923)
