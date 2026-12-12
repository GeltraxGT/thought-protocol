"""Simulation benchmark for the Thought Protocol (Slice B).

Toy problem: identify the culprit among ``K`` candidates (default 6) from
private, noisy clues (see ``thought.agents``). Three communication modes
are compared on identical trials for a given seed:

* ``"isolated"`` -- each agent decides alone; nothing is shared.
* ``"result"`` -- agents share only their final answer; the group answer
  is the majority vote, ties broken by the highest summed voter
  confidence, then by the lowest candidate index.
* ``"thought"`` -- agents publish evidence thoughts (one per clue) and a
  hypothesis thought to a ``ThoughtGraph``, challenge thoughts that
  contradict their own conclusion under the policy in
  ``thought.agents.Agent.should_challenge``, and a poisoned agent whose
  fabricated thoughts are challenged retracts them. The group answer is
  the claim with the highest consensus confidence.

Two scenarios: ``"standard"`` and ``"poisoned"`` (one agent confidently
pushes a wrong candidate with fabricated strong evidence; in thought mode
the others challenge it and it retracts, in result mode it simply votes
wrong confidently, in isolated mode it just decides wrong).

Metric definitions (exact):

* ``accuracy`` -- isolated: mean individual accuracy (fraction of agents
  whose own decision is the culprit, averaged over trials); result and
  thought: fraction of trials whose group answer is the culprit.
* ``mean_rounds`` -- isolated: 1 (decide); result: 2 (decide, share
  answers); thought: publish round + challenge round, plus a retraction
  round in trials where a retraction happens (so 2 or 3).
* ``mean_messages`` -- isolated: 0; result: ``n_agents`` (one shared final
  answer per agent); thought: total thoughts published per trial
  (evidence + hypotheses + challenges + retractions).
* ``consensus_rate`` -- fraction of trials reaching the 0.8 bar, where
  the bar is: thought: top claim consensus confidence >= 0.8; result:
  winner vote share >= 0.8; isolated: mean over agents of the indicator
  that the agent's own decision confidence >= 0.8, averaged over trials.
  Consensus is not correctness: a group can be confidently wrong.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .agents import (
    CHALLENGE_STRENGTH,
    FABRICATED_EVIDENCE_CONFIDENCE,
    FABRICATED_EVIDENCE_COUNT,
    FABRICATED_HYPOTHESIS_CONFIDENCE,
    HYPOTHESIS_CONFIDENCE_CAP,
    Trial,
    generate_trial,
)
from .graph import ThoughtGraph
from .protocol import Thought, ThoughtKind, make_thought

MODES = ("isolated", "result", "thought")
SCENARIOS = ("standard", "poisoned")
CONSENSUS_THRESHOLD = 0.8


def claim_for(candidate: int) -> str:
    return f"candidate-{candidate}"


@dataclass
class TrialOutcome:
    """Per-trial result; ``accuracy`` is this trial's contribution."""

    culprit: int
    answer: int | None  # group answer; None in isolated mode
    accuracy: float
    rounds: int
    messages: int
    consensus: float  # this trial's consensus_rate contribution
    trace: list[str] = field(default_factory=list)
    consensus_confidences: dict[int, float] = field(default_factory=dict)


def _run_isolated(trial: Trial, n_candidates: int) -> TrialOutcome:
    decisions = [agent.decide(n_candidates) for agent in trial.agents]
    correct = sum(1 for candidate, _ in decisions if candidate == trial.culprit)
    confident = sum(
        1 for _, confidence in decisions if confidence >= CONSENSUS_THRESHOLD
    )
    n_agents = len(trial.agents)
    return TrialOutcome(
        culprit=trial.culprit,
        answer=None,
        accuracy=correct / n_agents,
        rounds=1,
        messages=0,
        consensus=confident / n_agents,
        trace=[
            f"{agent.name} decides {claim_for(candidate)} "
            f"(confidence {confidence:.2f})"
            for agent, (candidate, confidence) in zip(trial.agents, decisions)
        ],
    )


def _run_result(trial: Trial, n_candidates: int) -> TrialOutcome:
    decisions = [agent.decide(n_candidates) for agent in trial.agents]
    votes: dict[int, list[float]] = {}
    for candidate, confidence in decisions:
        votes.setdefault(candidate, []).append(confidence)
    answer = max(
        votes, key=lambda c: (len(votes[c]), sum(votes[c]), -c)
    )
    vote_share = len(votes[answer]) / len(trial.agents)
    return TrialOutcome(
        culprit=trial.culprit,
        answer=answer,
        accuracy=1.0 if answer == trial.culprit else 0.0,
        rounds=2,
        messages=len(trial.agents),
        consensus=1.0 if vote_share >= CONSENSUS_THRESHOLD else 0.0,
        trace=[
            f"{agent.name} votes {claim_for(candidate)} "
            f"(confidence {confidence:.2f})"
            for agent, (candidate, confidence) in zip(trial.agents, decisions)
        ]
        + [f"majority answer: {claim_for(answer)} (vote share {vote_share:.2f})"],
    )


def _run_thought(trial: Trial, n_candidates: int) -> TrialOutcome:
    graph = ThoughtGraph()
    trace: list[str] = []
    messages = 0
    # (thought, claimed candidate) for every hypothesis/evidence thought.
    published: list[tuple[Thought, int]] = []
    fabricated: list[tuple[Thought, int]] = []

    def publish(thought: Thought, candidate: int, line: str) -> Thought:
        nonlocal messages
        graph.publish(thought)
        messages += 1
        trace.append(line)
        if thought.kind in (ThoughtKind.HYPOTHESIS, ThoughtKind.EVIDENCE):
            published.append((thought, candidate))
        return thought

    # Round 1: publish evidence + hypothesis thoughts.
    for agent in trial.agents:
        if agent.poisoned:
            assert agent.fabricated_candidate is not None
            candidate = agent.fabricated_candidate
            evidence_ids: list[str] = []
            for _ in range(FABRICATED_EVIDENCE_COUNT):
                thought = publish(
                    make_thought(
                        agent.name,
                        ThoughtKind.EVIDENCE,
                        claim_for(candidate),
                        FABRICATED_EVIDENCE_CONFIDENCE,
                        tick=1,
                        note="fabricated evidence",
                    ),
                    candidate,
                    f"{agent.name} publishes EVIDENCE {claim_for(candidate)} "
                    f"(confidence {FABRICATED_EVIDENCE_CONFIDENCE:.2f})",
                )
                evidence_ids.append(thought.id)
                fabricated.append((thought, candidate))
            thought = publish(
                make_thought(
                    agent.name,
                    ThoughtKind.HYPOTHESIS,
                    claim_for(candidate),
                    FABRICATED_HYPOTHESIS_CONFIDENCE,
                    parents=tuple(evidence_ids),
                    tick=1,
                    note="fabricated hypothesis",
                ),
                candidate,
                f"{agent.name} publishes HYPOTHESIS {claim_for(candidate)} "
                f"(confidence {FABRICATED_HYPOTHESIS_CONFIDENCE:.2f})",
            )
            fabricated.append((thought, candidate))
            continue

        evidence_ids = []
        for clue in agent.clues:
            thought = publish(
                make_thought(
                    agent.name,
                    ThoughtKind.EVIDENCE,
                    claim_for(clue.candidate),
                    clue.reliability,
                    tick=1,
                    note="private clue",
                ),
                clue.candidate,
                f"{agent.name} publishes EVIDENCE {claim_for(clue.candidate)} "
                f"(confidence {clue.reliability:.2f})",
            )
            evidence_ids.append(thought.id)
        candidate, confidence = agent.decide(n_candidates)
        stated = min(confidence, HYPOTHESIS_CONFIDENCE_CAP)
        publish(
            make_thought(
                agent.name,
                ThoughtKind.HYPOTHESIS,
                claim_for(candidate),
                stated,
                parents=tuple(evidence_ids),
                tick=1,
            ),
            candidate,
            f"{agent.name} publishes HYPOTHESIS {claim_for(candidate)} "
            f"(confidence {stated:.2f})",
        )

    # Round 2: challenges. Snapshot first so challenges published in this
    # round are not themselves challenged.
    challenged_fabricated = False
    for agent in trial.agents:
        for thought, candidate in list(published):
            if agent.should_challenge(
                author=thought.author,
                claim_candidate=candidate,
                claim_confidence=thought.confidence,
                n_candidates=n_candidates,
            ):
                publish(
                    make_thought(
                        agent.name,
                        ThoughtKind.CHALLENGE,
                        thought.claim,
                        CHALLENGE_STRENGTH,
                        target=thought.id,
                        tick=2,
                        note="contradicts my own evidence",
                    ),
                    candidate,
                    f"{agent.name} publishes CHALLENGE on {thought.author}'s "
                    f"{thought.kind.name.lower()} {thought.claim} "
                    f"(confidence {thought.confidence:.2f})",
                )
                if any(thought.id == fab.id for fab, _ in fabricated):
                    challenged_fabricated = True

    # Round 3 (only if a retraction happens): a challenged poisoned agent
    # retracts all of its fabricated thoughts.
    rounds = 2
    if challenged_fabricated:
        rounds = 3
        for thought, candidate in fabricated:
            publish(
                make_thought(
                    thought.author,
                    ThoughtKind.RETRACTION,
                    thought.claim,
                    0.9,
                    target=thought.id,
                    tick=3,
                    note="retracted after challenge",
                ),
                candidate,
                f"{thought.author} publishes RETRACTION of its "
                f"{thought.kind.name.lower()} {thought.claim}",
            )

    confidences = {
        candidate: graph.consensus(claim_for(candidate))["confidence"]
        for candidate in range(n_candidates)
    }
    answer = max(range(n_candidates), key=lambda c: (confidences[c], -c))
    trace.append(
        "consensus: "
        + ", ".join(
            f"{claim_for(c)}={confidences[c]:.3f}" for c in range(n_candidates)
        )
    )
    trace.append(f"group answer: {claim_for(answer)}")
    return TrialOutcome(
        culprit=trial.culprit,
        answer=answer,
        accuracy=1.0 if answer == trial.culprit else 0.0,
        rounds=rounds,
        messages=messages,
        consensus=(
            1.0 if confidences[answer] >= CONSENSUS_THRESHOLD else 0.0
        ),
        trace=trace,
        consensus_confidences=confidences,
    )


_RUNNERS = {
    "isolated": _run_isolated,
    "result": _run_result,
    "thought": _run_thought,
}


def _validate(
    *, trials: int, n_agents: int, n_candidates: int, mode: str, scenario: str
) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if n_agents < 1:
        raise ValueError(f"n_agents must be >= 1, got {n_agents}")
    if n_candidates < 2:
        raise ValueError(f"n_candidates must be >= 2, got {n_candidates}")


def run_trial(
    *,
    seed: int = 42,
    n_agents: int = 5,
    n_candidates: int = 6,
    mode: str = "thought",
    scenario: str = "standard",
) -> TrialOutcome:
    """Run a single trial (used by the CLI demo). Deterministic per seed."""
    _validate(
        trials=1,
        n_agents=n_agents,
        n_candidates=n_candidates,
        mode=mode,
        scenario=scenario,
    )
    trial = generate_trial(
        random.Random(seed),
        n_agents=n_agents,
        n_candidates=n_candidates,
        scenario=scenario,
    )
    return _RUNNERS[mode](trial, n_candidates)


def run_simulation(
    seed: int = 42,
    trials: int = 200,
    n_agents: int = 5,
    n_candidates: int = 6,
    mode: str = "thought",
    scenario: str = "standard",
) -> dict:
    """Run ``trials`` trials and return aggregate metrics.

    Returns ``{mode, scenario, trials, accuracy, mean_rounds,
    mean_messages, consensus_rate}`` with the exact definitions in the
    module docstring. Deterministic per ``seed``: the same seed, mode and
    scenario always produce the same dict, and the three modes see
    identical trials for a given seed and scenario.
    """
    _validate(
        trials=trials,
        n_agents=n_agents,
        n_candidates=n_candidates,
        mode=mode,
        scenario=scenario,
    )
    rng = random.Random(seed)
    runner = _RUNNERS[mode]
    outcomes = [
        runner(
            generate_trial(
                rng,
                n_agents=n_agents,
                n_candidates=n_candidates,
                scenario=scenario,
            ),
            n_candidates,
        )
        for _ in range(trials)
    ]
    return {
        "mode": mode,
        "scenario": scenario,
        "trials": trials,
        "accuracy": sum(o.accuracy for o in outcomes) / trials,
        "mean_rounds": sum(o.rounds for o in outcomes) / trials,
        "mean_messages": sum(o.messages for o in outcomes) / trials,
        "consensus_rate": sum(o.consensus for o in outcomes) / trials,
    }
