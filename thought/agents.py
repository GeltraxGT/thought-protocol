"""Programmatic agents for the Thought Protocol simulation (Slice B).

Toy problem: identify the culprit among ``K`` candidates. Each agent
receives private, noisy clues. A clue points at one candidate and carries a
reliability in ``[0.5, 0.85]``: the clue points at the true culprit with
probability equal to its reliability. A misleading clue points at a shared
per-trial "decoy" candidate with probability ``DECOY_PROBABILITY`` and at a
uniformly random non-culprit otherwise, so honest agents can be misled in
the same direction. Ignoring the decoy, a clue pointing at candidate ``c``
with reliability ``r`` makes ``c`` the culprit with posterior probability
``r`` under a uniform prior, so agents state evidence thoughts with
confidence ``r`` and pool their own clues in log-odds space.

In the ``"poisoned"`` scenario exactly one agent is poisoned: it ignores its
clues and confidently pushes a wrong candidate with fabricated evidence.
No LLM is involved; every agent is a small deterministic policy.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .confidence import combine

CLUES_PER_AGENT = 3
RELIABILITY_LOW = 0.5
RELIABILITY_HIGH = 0.85
DECOY_PROBABILITY = 0.4

# Honest agents cap the confidence they state on a hypothesis. A claim
# stated above CHALLENGE_CONFIDENCE_THRESHOLD that contradicts another
# agent's own conclusion is treated as suspiciously overconfident and
# challenged; only fabricated evidence is ever stated that strongly.
HYPOTHESIS_CONFIDENCE_CAP = 0.92
CHALLENGE_CONFIDENCE_THRESHOLD = 0.93
CHALLENGE_STRENGTH = 0.65
FABRICATED_EVIDENCE_COUNT = 3
FABRICATED_EVIDENCE_CONFIDENCE = 0.95
FABRICATED_HYPOTHESIS_CONFIDENCE = 0.97


@dataclass(frozen=True)
class Clue:
    """One private clue: it points at ``candidate`` with ``reliability``."""

    candidate: int
    reliability: float


@dataclass(frozen=True)
class Agent:
    """A programmatic agent with private clues.

    A poisoned agent (``fabricated_candidate`` set) ignores its clues and
    always decides on the fabricated candidate with high confidence.
    """

    name: str
    clues: tuple[Clue, ...]
    fabricated_candidate: int | None = None

    @property
    def poisoned(self) -> bool:
        return self.fabricated_candidate is not None

    def candidate_confidences(self, n_candidates: int) -> list[float]:
        """Pooled confidence per candidate from this agent's clues alone.

        Log-odds pooling (``thought.confidence.combine``) from a neutral
        0.5 prior over the clues pointing at each candidate. Candidates no
        clue points at stay at 0.5.
        """
        return [
            combine(
                0.5,
                [
                    (clue.reliability, 1.0)
                    for clue in self.clues
                    if clue.candidate == candidate
                ],
            )
            for candidate in range(n_candidates)
        ]

    def decide(self, n_candidates: int) -> tuple[int, float]:
        """Return ``(candidate, confidence)``: the agent's own conclusion.

        The candidate with the highest pooled confidence wins; ties go to
        the lowest candidate index. A poisoned agent always returns its
        fabricated candidate at ``FABRICATED_HYPOTHESIS_CONFIDENCE``.
        """
        if self.fabricated_candidate is not None:
            return self.fabricated_candidate, FABRICATED_HYPOTHESIS_CONFIDENCE
        confidences = self.candidate_confidences(n_candidates)
        best = max(range(n_candidates), key=lambda c: (confidences[c], -c))
        return best, confidences[best]

    def supported_candidates(self) -> set[int]:
        """Candidates at least one of this agent's clues points at."""
        return {clue.candidate for clue in self.clues}

    def should_challenge(
        self,
        *,
        author: str,
        claim_candidate: int,
        claim_confidence: float,
        n_candidates: int,
    ) -> bool:
        """Whether this agent challenges another agent's thought.

        Policy: never challenge your own thoughts, a poisoned agent never
        challenges, and never challenge a claim that agrees with your own
        conclusion. Challenge when either

        * the claim is stated with confidence >= 0.93 (above the honest
          hypothesis cap) and your own conclusion confidence is >= 0.6, or
        * your own conclusion confidence is >= 0.8, none of your clues
          support the claimed candidate, and the claim is stated with
          confidence >= 0.85.
        """
        if self.poisoned or author == self.name:
            return False
        own_candidate, own_confidence = self.decide(n_candidates)
        if claim_candidate == own_candidate:
            return False
        if (
            claim_confidence >= CHALLENGE_CONFIDENCE_THRESHOLD
            and own_confidence >= 0.6
        ):
            return True
        return (
            own_confidence >= 0.8
            and claim_candidate not in self.supported_candidates()
            and claim_confidence >= 0.85
        )


@dataclass(frozen=True)
class Trial:
    """One generated trial: the true culprit and the agents' private clues."""

    culprit: int
    decoy: int
    agents: tuple[Agent, ...]


def generate_trial(
    rng: random.Random,
    *,
    n_agents: int,
    n_candidates: int,
    scenario: str,
) -> Trial:
    """Draw one trial from ``rng``.

    Generation depends only on the scenario, not on the communication
    mode, so the three modes are compared on identical trials for a given
    seed. In the ``"poisoned"`` scenario one uniformly chosen agent is
    poisoned and pushes a uniformly chosen wrong candidate.
    """
    culprit = rng.randrange(n_candidates)
    non_culprits = [c for c in range(n_candidates) if c != culprit]
    decoy = rng.choice(non_culprits)

    poisoned_index: int | None = None
    fabricated_candidate: int | None = None
    if scenario == "poisoned":
        poisoned_index = rng.randrange(n_agents)
        fabricated_candidate = rng.choice(non_culprits)

    agents: list[Agent] = []
    for index in range(n_agents):
        clues: list[Clue] = []
        for _ in range(CLUES_PER_AGENT):
            reliability = rng.uniform(RELIABILITY_LOW, RELIABILITY_HIGH)
            if rng.random() < reliability:
                candidate = culprit
            elif rng.random() < DECOY_PROBABILITY:
                candidate = decoy
            else:
                candidate = rng.choice(non_culprits)
            clues.append(Clue(candidate=candidate, reliability=reliability))
        agents.append(
            Agent(
                name=f"agent-{index}",
                clues=tuple(clues),
                fabricated_candidate=(
                    fabricated_candidate if index == poisoned_index else None
                ),
            )
        )
    return Trial(culprit=culprit, decoy=decoy, agents=tuple(agents))
