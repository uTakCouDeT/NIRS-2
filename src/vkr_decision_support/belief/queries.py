"""Read-only helpers for belief state values."""

from vkr_decision_support.domain import AccessLevel, BeliefState
from vkr_decision_support.belief.validation import validate_access_belief, validate_probability


def access_probability(belief: BeliefState, node_id: str, level: AccessLevel | int) -> float:
    distribution = validate_access_belief(belief, node_id)
    return distribution.probability_for(AccessLevel(level))


def compromised_probability(belief: BeliefState, node_id: str) -> float:
    distribution = validate_access_belief(belief, node_id)
    return distribution.p_compromised


def most_likely_access_level(belief: BeliefState, node_id: str) -> AccessLevel:
    distribution = validate_access_belief(belief, node_id)
    return max(AccessLevel, key=distribution.probability_for)


def attacker_type_probability(belief: BeliefState, attacker_type: str) -> float:
    return validate_probability(
        belief.attacker_type_belief.get(attacker_type, 0.0),
        label=f"attacker type '{attacker_type}' probability",
    )


def attacker_goal_probability(belief: BeliefState, attacker_goal: str) -> float:
    return validate_probability(
        belief.attacker_goal_belief.get(attacker_goal, 0.0),
        label=f"attacker goal '{attacker_goal}' probability",
    )
