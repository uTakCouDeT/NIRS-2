"""Belief-layer errors."""


class BeliefError(Exception):
    """Base class for belief-layer errors."""


class MissingInitialBeliefError(BeliefError):
    """Raised when a scenario does not define initial belief."""


class MissingAccessBeliefError(BeliefError):
    """Raised when a node has no access-level belief distribution."""


class InvalidProbabilityError(BeliefError):
    """Raised when a probability value is not numeric or outside [0, 1]."""


class InvalidDistributionError(BeliefError):
    """Raised when a probability distribution is malformed."""
