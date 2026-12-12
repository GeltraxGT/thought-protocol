# Thought Protocol

**Agents share reasoning, not just results.**

Most multi-agent systems pass final answers around: a vote, a verdict, a
confidence number with no visible workings. Thought Protocol makes the
*reasoning itself* the message. Hypotheses, evidence, endorsements,
challenges and retractions are protocol messages with authors, parents and
confidences. Other agents subscribe, challenge what they disagree with, and
build on what they trust. Consensus is not a vote — it is pooled confidence
in log-odds space, and when a thought is retracted, everything derived from
it goes stale automatically.

- **Live demo:** https://geltraxgt.github.io/thought-protocol/
- **Specification:** [SPEC.md](SPEC.md) (RFC-style, explicitly not an IETF document)
- **Build contract:** [CONTRACT.md](CONTRACT.md)

![Thoughts flying between agents, poisoned scenario](docs/screenshots/thoughts.gif)

![Consensus after challenge and retraction](docs/screenshots/demo-consensus.png)

> Honest label: the agents here are programmatic (no LLM), the problems are
> toy problems, and confidence is a pooling score, not a calibrated
> probability. This is a protocol sketch with a working reference
> implementation, not a production multi-agent framework.

## The five message types

| Kind | Meaning |
|---|---|
| `HYPOTHESIS` | "I believe claim X, confidence c." |
| `EVIDENCE` | "Observation supporting claim X, confidence c." May cite parent thoughts it derives from. |
| `ENDORSEMENT` | Targets another thought; boosts its effective confidence. |
| `CHALLENGE` | Targets another thought; discounts its effective confidence. |
| `RETRACTION` | Author-only. Withdraws a thought; its dependents go stale transitively. Irreversible. |

Every thought carries `id`, `author`, `kind`, `claim`, `confidence` in
(0, 1) exclusive, `parents` (thoughts it builds on), `target` (for
endorsement/challenge/retraction), `tick`, and a free-text `note`.

## Confidence algebra

Confidence pools in log-odds space:

```
consensus(claim) = sigmoid( Σ logit(effective_confidence(t)) )
                   over active hypothesis/evidence thoughts t for the claim,
                   with a neutral 0.5 prior
```

A thought at confidence 0.5 is neutral (`logit(0.5) = 0`) — it moves
nothing. Endorsements add their log-odds to the target's effective
confidence; challenges subtract theirs. Retracted thoughts contribute
exactly nothing, and neither do thoughts derived from them.

## Simulation benchmark

Toy problem: identify the culprit among 6 candidates. Five agents each get
private noisy clues (3 clues, reliability 0.5–0.85; misleading clues are
biased toward a shared decoy, so honest agents can be wrong together).
Three sharing modes see identical trials. In the *poisoned* scenario one
agent confidently pushes a wrong candidate with fabricated strong evidence:
in result mode it just votes wrong with high confidence; in thought mode
the others challenge its thoughts and it retracts them.

Seed 42, 300 trials per cell, reproducible with `python3 benchmarks/bench.py`
(raw data in [benchmarks/results.json](benchmarks/results.json)):

| mode | scenario | accuracy | rounds | messages | consensus |
|---|---|---:|---:|---:|---:|
| isolated | standard | 0.810 | 1.00 | 0.0 | 0.674 |
| result | standard | 0.990 | 2.00 | 5.0 | 0.763 |
| thought | standard | 0.987 | 2.00 | 20.3 | 1.000 |
| isolated | poisoned | 0.639 | 1.00 | 0.0 | 0.715 |
| result | poisoned | 0.947 | 2.00 | 5.0 | 0.390 |
| thought | poisoned | 0.980 | 3.00 | 39.3 | 1.000 |

Definitions: isolated accuracy is mean individual accuracy; consensus is
the fraction of trials clearing a 0.8 bar (pooled confidence for thought
mode, vote share for result mode, individual confidence for isolated);
messages counts thoughts published (thought), votes cast (result), or zero
(isolated). Exact definitions are in `thought/sim.py` docstrings.

**Honest reading.** In the standard scenario thought-sharing does *not*
beat result-only sharing: 0.987 vs 0.990 accuracy at roughly 4× the
messages. When everyone is honest, a vote already captures most of the
value. The win is the poisoned scenario: 0.947 → 0.980, because a
confident wrong *answer* cannot be argued with, but confident wrong
*reasoning* can be challenged and retracted. Note also that thought-mode
consensus saturates at 1.000 — it is confidently wrong in the ~1–2% of
trials it misses. Log-odds pooling assumes independence; correlated clues
(the shared decoy) violate that, and pooled confidence overstates
certainty. That is a real property of the design, not a benchmark bug.

## Quickstart

```bash
git clone https://github.com/GeltraxGT/thought-protocol.git
cd thought-protocol
python3 -m thought.cli demo    # one poisoned trial: publish → challenge → retract → consensus
python3 -m thought.cli bench   # table + JSON
python3 benchmarks/bench.py    # writes benchmarks/results.json
python3 -m unittest discover -s tests -v
```

Python 3.10+, standard library only.

## Layout

- `thought/protocol.py` — message types and validation
- `thought/confidence.py` — log-odds algebra
- `thought/graph.py` — thought graph, subscription, retraction propagation, consensus
- `thought/agents.py`, `thought/sim.py` — programmatic agents + simulation
- `thought/cli.py` — `demo|bench`
- `web/` — self-contained demo (thoughts flying between agents; simulation
  mirroring the protocol rules, deterministic seed 42)
- `SPEC.md` — the protocol specification, including security considerations

## Honest limits

- Programmatic agents and a toy culprit problem. Nothing here shows how
  LLM agents would behave with real reasoning traces.
- Confidence is a pooling score, not a calibrated probability; log-odds
  pooling double-counts correlated evidence.
- No transport, authentication or persistence in v1 — the graph is
  in-memory and author identity is just a string. Thought spam, confidence
  inflation, Sybil authors and echo chambers are discussed in SPEC.md,
  not solved.
- Retraction is author-only and irreversible; a malicious author simply
  never retracts. Challenges discount but cannot delete.
- Challenge policy in the simulation is hand-tuned thresholds, not learned.

## Future work

Signed thoughts and author reputation weighting; correlation-aware pooling
(discount evidence sharing parents); transport over a wire protocol;
thought budgets / rate limits; LLM-agent adapter emitting structured
thoughts; consensus with abstention.

MIT licensed.
