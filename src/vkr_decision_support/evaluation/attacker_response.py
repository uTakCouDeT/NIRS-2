"""Deterministic attacker response weighting over attacker bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from math import exp, isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

from vkr_decision_support.bundles import AttackerActionBundleCandidate
from vkr_decision_support.domain import Actor
from vkr_decision_support.evaluation.errors import InvalidAttackerResponseConfigError
from vkr_decision_support.evaluation.model import AttackerUtilityEstimate, UnsupportedComponent


class AttackerResponseMode(str, Enum):
    """Supported deterministic response modes."""

    WORST_CASE = "worst_case"
    BOUNDED_RATIONAL = "bounded_rational"
    UNIFORM = "uniform"


@dataclass(frozen=True, slots=True)
class AttackerResponseConfig:
    """Explicit defaults for deterministic attacker response evaluation."""

    mode: AttackerResponseMode | str = AttackerResponseMode.BOUNDED_RATIONAL
    rationality_lambda: float = 1.0
    fallback_utility: float = 0.0
    proxy_utility_metadata_key: str | None = None
    max_bundles_considered: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", AttackerResponseMode(self.mode))
        object.__setattr__(
            self,
            "rationality_lambda",
            _validate_non_negative_number(self.rationality_lambda, label="rationality_lambda"),
        )
        object.__setattr__(
            self,
            "fallback_utility",
            _validate_finite_number(self.fallback_utility, label="fallback_utility"),
        )
        if self.proxy_utility_metadata_key is not None and not self.proxy_utility_metadata_key:
            raise InvalidAttackerResponseConfigError("proxy_utility_metadata_key must be non-empty when provided.")
        if self.max_bundles_considered is not None:
            if isinstance(self.max_bundles_considered, bool) or not isinstance(self.max_bundles_considered, int):
                raise InvalidAttackerResponseConfigError("max_bundles_considered must be an integer when provided.")
            if self.max_bundles_considered < 1:
                raise InvalidAttackerResponseConfigError("max_bundles_considered must be at least 1 when provided.")


@dataclass(frozen=True, slots=True)
class AttackerBundleResponse:
    """Response-model output for one attacker bundle candidate."""

    bundle: AttackerActionBundleCandidate
    utility: float | None
    probability: float
    rank: int
    reasons: tuple[str, ...]
    unsupported_components: tuple[UnsupportedComponent, ...] = ()

    def __post_init__(self) -> None:
        if self.utility is not None:
            object.__setattr__(self, "utility", _validate_finite_number(self.utility, label="utility"))
        object.__setattr__(self, "probability", _validate_probability(self.probability, label="probability"))
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "unsupported_components", tuple(self.unsupported_components))

    @property
    def bundle_id(self) -> str:
        return self.bundle.bundle_id


@dataclass(frozen=True, slots=True)
class AttackerResponseResult:
    """Deterministic distribution or selection over attacker bundle candidates."""

    mode: AttackerResponseMode
    responses: tuple[AttackerBundleResponse, ...]
    selected_bundle_id: str | None = None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "responses", tuple(self.responses))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "notes", tuple(self.notes))


def evaluate_attacker_response(
    *,
    attacker_bundles: Sequence[AttackerActionBundleCandidate],
    utility_estimates: Sequence[AttackerUtilityEstimate] | Mapping[str, AttackerUtilityEstimate] | None = None,
    config: AttackerResponseConfig | None = None,
) -> AttackerResponseResult:
    """Rank and weight already generated attacker bundles without sampling."""

    response_config = config or AttackerResponseConfig()
    utility_by_bundle = _utility_map(utility_estimates)
    bundles, warnings = _applicable_bundles(attacker_bundles, response_config)
    if not bundles:
        return AttackerResponseResult(
            mode=response_config.mode,
            responses=(),
            selected_bundle_id=None,
            warnings=(*warnings, "no applicable attacker bundles were provided"),
            notes=("attacker response evaluation is deterministic and side-effect free",),
        )

    scored = tuple(_score_bundle(bundle, utility_by_bundle, response_config) for bundle in bundles)
    warnings = (*warnings, *_utility_warnings(scored))

    if response_config.mode is AttackerResponseMode.UNIFORM:
        probabilities = _uniform_probabilities(scored)
        selected_bundle_id = None
        mode_reason = "uniform mode assigns equal probability to applicable attacker bundles"
    elif response_config.mode is AttackerResponseMode.WORST_CASE:
        probabilities, selected_bundle_id = _worst_case_probabilities(scored)
        mode_reason = "worst-case mode selects the highest attacker utility bundle"
    else:
        if not any(item.utility_available for item in scored):
            probabilities = _uniform_probabilities(scored)
            selected_bundle_id = None
            mode_reason = "bounded-rational mode fell back to uniform probabilities because utility was unavailable"
            warnings = (*warnings, "bounded-rational response used uniform fallback because no utility was available")
        else:
            probabilities = _softmax_probabilities(scored, response_config.rationality_lambda)
            selected_bundle_id = None
            mode_reason = "bounded-rational mode uses stable softmax over attacker utility"

    ranked = _rank_scores(scored)
    responses = tuple(
        AttackerBundleResponse(
            bundle=item.bundle,
            utility=item.utility,
            probability=probabilities[item.bundle.bundle_id],
            rank=ranked[item.bundle.bundle_id],
            reasons=(*item.reasons, mode_reason),
            unsupported_components=item.unsupported_components,
        )
        for item in sorted(scored, key=lambda entry: (ranked[entry.bundle.bundle_id], entry.bundle.bundle_id))
    )

    return AttackerResponseResult(
        mode=response_config.mode,
        responses=responses,
        selected_bundle_id=selected_bundle_id,
        warnings=tuple(dict.fromkeys(warnings)),
        notes=(
            "attacker response evaluation is deterministic and side-effect free",
            "attacker response evaluation does not sample attacker actions",
            "attacker response evaluation is not a one-step solver",
        ),
    )


@dataclass(frozen=True, slots=True)
class _ScoredBundle:
    bundle: AttackerActionBundleCandidate
    utility: float | None
    score: float
    utility_available: bool
    reasons: tuple[str, ...]
    unsupported_components: tuple[UnsupportedComponent, ...]


def _utility_map(
    utility_estimates: Sequence[AttackerUtilityEstimate] | Mapping[str, AttackerUtilityEstimate] | None,
) -> Mapping[str, AttackerUtilityEstimate]:
    if utility_estimates is None:
        return MappingProxyType({})
    if isinstance(utility_estimates, Mapping):
        return MappingProxyType(dict(utility_estimates))
    return MappingProxyType({estimate.attacker_bundle_id: estimate for estimate in utility_estimates})


def _applicable_bundles(
    bundles: Sequence[AttackerActionBundleCandidate],
    config: AttackerResponseConfig,
) -> tuple[tuple[AttackerActionBundleCandidate, ...], tuple[str, ...]]:
    applicable: list[AttackerActionBundleCandidate] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for bundle in sorted(bundles, key=lambda item: item.bundle_id):
        if bundle.actor is not Actor.ATTACKER:
            warnings.append(f"bundle '{bundle.bundle_id}' ignored because actor is not attacker")
            continue
        if bundle.bundle_id in seen:
            warnings.append(f"duplicate attacker bundle '{bundle.bundle_id}' ignored")
            continue
        seen.add(bundle.bundle_id)
        applicable.append(bundle)
        if config.max_bundles_considered is not None and len(applicable) >= config.max_bundles_considered:
            break
    return tuple(applicable), tuple(warnings)


def _score_bundle(
    bundle: AttackerActionBundleCandidate,
    utility_by_bundle: Mapping[str, AttackerUtilityEstimate],
    config: AttackerResponseConfig,
) -> _ScoredBundle:
    estimate = utility_by_bundle.get(bundle.bundle_id)
    if estimate is not None:
        reasons = [f"utility came from attacker utility estimate for bundle '{bundle.bundle_id}'"]
        unsupported = tuple(estimate.unsupported_components)
        if unsupported:
            reasons.append("utility estimate includes unsupported components")
        return _ScoredBundle(
            bundle=bundle,
            utility=estimate.total_utility,
            score=estimate.total_utility,
            utility_available=True,
            reasons=tuple(reasons),
            unsupported_components=unsupported,
        )

    proxy = _proxy_utility(bundle, config.proxy_utility_metadata_key)
    if proxy is not None:
        return _ScoredBundle(
            bundle=bundle,
            utility=None,
            score=proxy,
            utility_available=False,
            reasons=(f"utility unavailable; proxy metadata '{config.proxy_utility_metadata_key}' was used",),
            unsupported_components=(),
        )

    return _ScoredBundle(
        bundle=bundle,
        utility=None,
        score=config.fallback_utility,
        utility_available=False,
        reasons=("utility unavailable; configured fallback utility was used",),
        unsupported_components=(),
    )


def _proxy_utility(bundle: AttackerActionBundleCandidate, key: str | None) -> float | None:
    if key is None:
        return None
    value = bundle.metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    number = float(value)
    if not isfinite(number):
        return None
    return number


def _uniform_probabilities(scored: tuple[_ScoredBundle, ...]) -> Mapping[str, float]:
    probability = 1.0 / len(scored)
    return MappingProxyType({item.bundle.bundle_id: probability for item in scored})


def _softmax_probabilities(scored: tuple[_ScoredBundle, ...], rationality_lambda: float) -> Mapping[str, float]:
    scores = [item.score for item in scored]
    scaled = [rationality_lambda * score for score in scores]
    offset = max(scaled)
    exponentials = [exp(value - offset) for value in scaled]
    denominator = sum(exponentials)
    if denominator == 0.0:
        return _uniform_probabilities(scored)
    return MappingProxyType(
        {
            item.bundle.bundle_id: value / denominator
            for item, value in zip(scored, exponentials, strict=True)
        }
    )


def _worst_case_probabilities(scored: tuple[_ScoredBundle, ...]) -> tuple[Mapping[str, float], str]:
    selected = max(scored, key=lambda item: (item.score, _negative_lexicographic_key(item.bundle.bundle_id)))
    return (
        MappingProxyType({item.bundle.bundle_id: 1.0 if item is selected else 0.0 for item in scored}),
        selected.bundle.bundle_id,
    )


def _rank_scores(scored: tuple[_ScoredBundle, ...]) -> Mapping[str, int]:
    ordered = sorted(scored, key=lambda item: (-item.score, item.bundle.bundle_id))
    return MappingProxyType({item.bundle.bundle_id: index + 1 for index, item in enumerate(ordered)})


def _utility_warnings(scored: tuple[_ScoredBundle, ...]) -> tuple[str, ...]:
    warnings: list[str] = []
    for item in scored:
        if not item.utility_available:
            warnings.append(f"utility unavailable for attacker bundle '{item.bundle.bundle_id}'")
        for component in item.unsupported_components:
            warnings.append(
                f"unsupported utility component for attacker bundle '{item.bundle.bundle_id}': {component.component}"
            )
    return tuple(warnings)


def _negative_lexicographic_key(value: str) -> tuple[int, ...]:
    return tuple(-ord(character) for character in value)


def _validate_probability(value: Any, *, label: str) -> float:
    number = _validate_non_negative_number(value, label=label)
    if number > 1.0:
        raise InvalidAttackerResponseConfigError(f"{label} must be within [0, 1].")
    return number


def _validate_non_negative_number(value: Any, *, label: str) -> float:
    number = _validate_finite_number(value, label=label)
    if number < 0.0:
        raise InvalidAttackerResponseConfigError(f"{label} must be non-negative.")
    return number


def _validate_finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidAttackerResponseConfigError(f"{label} must be numeric.")
    number = float(value)
    if not isfinite(number):
        raise InvalidAttackerResponseConfigError(f"{label} must be finite.")
    return number
