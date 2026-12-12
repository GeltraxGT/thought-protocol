"""Confidence algebra: log-odds pooling.

Confidences are probabilities in ``(0, 1)``. They are combined in log-odds
(logit) space, where independent pieces of evidence add:

    combine(prior, [(c1, w1), (c2, w2), ...])
        = sigmoid(logit(prior) + w1 * logit(c1) + w2 * logit(c2) + ...)

A contribution at confidence 0.5 is neutral (``logit(0.5) == 0``), a
contribution above 0.5 pushes the result up, and one below 0.5 pushes it
down. Weights scale a contribution's log-odds and must be non-negative.
"""

from __future__ import annotations

import math
from typing import Iterable

__all__ = ["logit", "sigmoid", "combine", "challenge_discount", "endorse_boost"]

_EPS = 1e-9


def _clamp(p: float) -> float:
    return min(max(p, _EPS), 1.0 - _EPS)


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def logit(p: float) -> float:
    """Log-odds of ``p``: ``log(p / (1 - p))``.

    ``p`` is clamped to ``[1e-9, 1 - 1e-9]`` first, so ``logit(0)`` and
    ``logit(1)`` return large finite values instead of infinities.
    """
    p = _clamp(_require_finite(p, "p"))
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    """Logistic sigmoid of ``x``, computed in a numerically stable way."""
    x = _require_finite(x, "x")
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def combine(prior: float, contributions: Iterable[tuple[float, float]]) -> float:
    """Pool ``contributions`` into ``prior`` by log-odds addition.

    Args:
        prior: Starting confidence.
        contributions: Iterable of ``(confidence, weight)`` pairs. Each
            weight must be ``>= 0``; a weight of 0 ignores that contribution.

    Returns:
        ``sigmoid(logit(prior) + sum(weight * logit(confidence)))``, or
        ``prior`` itself when there are no contributions.

    Raises:
        ValueError: If any weight is negative (or a value is not finite).
    """
    prior = _require_finite(prior, "prior")
    total = logit(prior)
    seen = False
    for confidence, weight in contributions:
        weight = _require_finite(weight, "weight")
        if weight < 0:
            raise ValueError(f"weight must be >= 0, got {weight!r}")
        total += weight * logit(confidence)
        seen = True
    if not seen:
        return float(prior)
    return sigmoid(total)


def challenge_discount(confidence: float, strength: float) -> float:
    """Discount ``confidence`` by a challenge of the given ``strength``.

    Returns ``sigmoid(logit(confidence) - strength)``. ``strength`` is in
    log-odds units and must be ``>= 0``; a strength of 0 is a no-op.
    """
    strength = _require_finite(strength, "strength")
    if strength < 0:
        raise ValueError(f"strength must be >= 0, got {strength!r}")
    return sigmoid(logit(confidence) - strength)


def endorse_boost(confidence: float, strength: float) -> float:
    """Boost ``confidence`` by an endorsement of the given ``strength``.

    Returns ``sigmoid(logit(confidence) + strength)``. ``strength`` is in
    log-odds units and must be ``>= 0``; a strength of 0 is a no-op.
    """
    strength = _require_finite(strength, "strength")
    if strength < 0:
        raise ValueError(f"strength must be >= 0, got {strength!r}")
    return sigmoid(logit(confidence) + strength)
