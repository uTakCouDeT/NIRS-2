"""Belief initialization from validated scenarios."""

from vkr_decision_support.domain import BeliefState, Scenario
from vkr_decision_support.belief.errors import MissingInitialBeliefError


def initialize_belief(scenario: Scenario) -> BeliefState:
    if scenario.initial_belief is None:
        raise MissingInitialBeliefError(f"Scenario '{scenario.id}' does not define initial_belief.")
    return scenario.initial_belief
