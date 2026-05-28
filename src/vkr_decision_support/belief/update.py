"""Small explicit observation-based belief update skeleton."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vkr_decision_support.domain import AccessLevelDistribution, BeliefState, Observation
from vkr_decision_support.belief.model import BeliefUpdateResult, BeliefUpdateStatus
from vkr_decision_support.belief.queries import compromised_probability
from vkr_decision_support.belief.validation import validate_access_belief, validate_probability

_SUPPORTED_BINARY_CONDITIONS = {"node_compromised", "compromised", "access_gt_0"}


def update_belief_with_observation(
    belief: BeliefState,
    observation: Observation,
    *,
    likelihoods: Mapping[str, Any] | None = None,
) -> BeliefUpdateResult:
    if not observation.likelihood_profile:
        return _unsupported(belief, observation, "Observation has no likelihood_profile.")
    if likelihoods is None:
        return _unsupported(belief, observation, "No likelihood mapping was provided.")

    raw_profile = likelihoods.get(observation.likelihood_profile)
    if raw_profile is None:
        return _unsupported(
            belief,
            observation,
            f"Likelihood profile '{observation.likelihood_profile}' was not provided.",
        )
    if not isinstance(raw_profile, Mapping):
        return _unsupported(belief, observation, "Likelihood profile must be a mapping.")

    condition = str(raw_profile.get("condition", ""))
    if condition not in _SUPPORTED_BINARY_CONDITIONS:
        return _unsupported(belief, observation, f"Unsupported likelihood condition '{condition}'.")

    node_id = _target_node_id(observation, raw_profile, belief)
    if node_id is None:
        return _unsupported(belief, observation, "Could not resolve a single target node with access belief.")

    try:
        p_if_true = _profile_probability(
            raw_profile,
            "p_observation_given_true",
            fallback_key="p_if_true",
        )
        p_if_false = _profile_probability(
            raw_profile,
            "p_observation_given_false",
            fallback_key="p_if_false",
        )
    except ValueError as exc:
        return _unsupported(belief, observation, str(exc))

    prior = compromised_probability(belief, node_id)
    denominator = prior * p_if_true + (1.0 - prior) * p_if_false
    if denominator <= 0.0:
        return _unsupported(belief, observation, "Bayesian update denominator is zero.")

    bayes_posterior = (prior * p_if_true) / denominator
    posterior = _smooth_with_observation_confidence(prior, bayes_posterior, observation.confidence)
    updated_distribution = _redistribute_compromised_probability(
        validate_access_belief(belief, node_id),
        posterior,
    )
    updated_belief = _replace_access_distribution(belief, node_id, updated_distribution)

    return BeliefUpdateResult(
        belief=updated_belief,
        status=BeliefUpdateStatus.UPDATED,
        reason="Applied binary compromised/not-compromised likelihood update.",
        observation_id=observation.id,
        updated_node_id=node_id,
        prior_compromised_probability=prior,
        posterior_compromised_probability=posterior,
        metadata={
            "likelihood_profile": observation.likelihood_profile,
            "p_observation_given_true": p_if_true,
            "p_observation_given_false": p_if_false,
            "bayes_posterior": bayes_posterior,
            "observation_confidence": observation.confidence,
        },
    )


def _unsupported(belief: BeliefState, observation: Observation, reason: str) -> BeliefUpdateResult:
    return BeliefUpdateResult(
        belief=belief,
        status=BeliefUpdateStatus.UNSUPPORTED,
        reason=reason,
        observation_id=observation.id,
    )


def _profile_probability(profile: Mapping[str, Any], key: str, *, fallback_key: str) -> float:
    if key in profile:
        value = profile[key]
    elif fallback_key in profile:
        value = profile[fallback_key]
    else:
        raise ValueError(f"Likelihood profile is missing '{key}'.")
    return validate_probability(value, label=key)


def _target_node_id(
    observation: Observation,
    profile: Mapping[str, Any],
    belief: BeliefState,
) -> str | None:
    explicit_node = profile.get("target_node_id") or profile.get("node_id")
    if isinstance(explicit_node, str):
        return explicit_node if explicit_node in belief.access_belief else None

    candidates = [node_id for node_id in observation.related_nodes if node_id in belief.access_belief]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _smooth_with_observation_confidence(prior: float, bayes_posterior: float, confidence: float) -> float:
    return prior * (1.0 - confidence) + bayes_posterior * confidence


def _redistribute_compromised_probability(
    distribution: AccessLevelDistribution,
    posterior_compromised: float,
) -> AccessLevelDistribution:
    prior_compromised = distribution.p_compromised
    if prior_compromised <= 0.0:
        user = posterior_compromised
        privileged = 0.0
        persistent = 0.0
    else:
        scale = posterior_compromised / prior_compromised
        user = distribution.user * scale
        privileged = distribution.privileged * scale
        persistent = distribution.persistent * scale

    return AccessLevelDistribution(
        no_access=1.0 - posterior_compromised,
        user=user,
        privileged=privileged,
        persistent=persistent,
    )


def _replace_access_distribution(
    belief: BeliefState,
    node_id: str,
    distribution: AccessLevelDistribution,
) -> BeliefState:
    data = belief.model_dump(mode="python")
    data["access_belief"][node_id] = distribution.model_dump(mode="python")
    return BeliefState.model_validate(data)
