# Thought Protocol — Specification

```
Status:        Experimental, version 1 (v1)
Category:      Informational
Authors:       GeltraxGT
Licence:       MIT
```

> **This is an RFC-style document. It is not an IETF document**, has not been
> reviewed by the IETF, IRTF, or any standards body, and carries no RFC number.
> The format is borrowed because it suits a protocol description, nothing more.

## Abstract

Thought Protocol is a message model for agents that share *reasoning*, not
just results. Instead of exchanging only final answers, agents publish
structured **thoughts**: hypotheses, the evidence behind them, endorsements of
other agents' thoughts, challenges to them, and retractions of their own
thoughts. Every thought carries a confidence in the open interval (0, 1).
Confidence is pooled across agents in log-odds space, so independent weak
signals accumulate, a confidence of 0.5 is exactly neutral, and disagreement
subtracts. Retracting a thought automatically deactivates everything derived
from it. Consensus on a claim is a defined function of the active thoughts
supporting it, not a vote count.

Version 1 specifies the message model, the confidence algebra, retraction
propagation, subscription, and the consensus function. It deliberately does
**not** specify a wire transport, serialisation format, identity, or
authentication (see [Honest limits](#11-honest-limits)).

## 1. Introduction

Multi-agent systems usually exchange conclusions: "the answer is X, confidence
0.8". A conclusion hides its support. A second agent cannot tell whether two
agreeing answers rest on independent evidence or on the same single clue
counted twice, cannot challenge one weak step without rejecting the whole
answer, and cannot learn that a conclusion it built on has been withdrawn.

Thought Protocol makes the intermediate steps first-class messages:

- A **hypothesis** states a claim with a confidence.
- **Evidence** supports a claim and may declare the thoughts it builds on
  (its *parents*), forming a derivation graph.
- An **endorsement** raises the effective confidence of another thought.
- A **challenge** lowers it, with a stated reason.
- A **retraction** withdraws the author's own thought and deactivates every
  thought derived from it.

Agents subscribe to the thought stream, react to thoughts that contradict
their own evidence, and read consensus off the pooled confidence per claim.

The reference implementation is the Python package in this repository
(`thought/`). Where this document and the code disagree, the code and its
tests are the ground truth for v1 behaviour, and the discrepancy is a bug in
one of them.

## 2. Terminology

The key words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** in this document
are to be interpreted as described in RFC 2119 style usage: MUST marks a rule
an implementation has to enforce to conform; SHOULD marks a strong
recommendation that may be departed from for a stated reason; MAY marks a
genuine option. (Referencing the convention does not make this an IETF
document.)

- **Agent** — a participant identified by an author string. In v1 an author
  string is just a label; nothing authenticates it.
- **Thought** — one immutable protocol message (Section 4).
- **Claim** — the proposition a thought is about, carried as a string. Two
  thoughts support the same claim iff their claim strings are exactly equal.
  v1 has no claim ontology, normalisation, or entailment.
- **Confidence** — a float in the open interval (0, 1) exclusive. 0.5 is
  neutral. Confidence is a pooling weight, **not** a calibrated probability
  (Section 11).
- **Parent** — a thought this thought was derived from. Parents form a DAG by
  construction: a thought can only name parents that already exist.
- **Target** — the single thought an endorsement, challenge, or retraction
  acts on.
- **Active** — a thought that is not retracted and has no retracted ancestor
  (Section 7). Only active thoughts contribute to consensus.
- **Stale** — inactive because an ancestor was retracted, rather than because
  the thought itself was retracted.
- **Consensus** — the pooled confidence for a claim, plus supporter and
  challenger counts (Section 9).
- **Tick** — a non-negative integer logical timestamp supplied by the author.
  v1 does not order or validate ticks beyond `tick >= 0`.

## 3. Protocol overview

```
   publish hypothesis/evidence ──►  ThoughtGraph  ──►  subscribers notified
   publish endorsement/challenge ─►  (validates,     (everyone except author)
   publish retraction ────────────►   stores, marks
                                      retractions)
                                            │
                                            ▼
                              effective confidence per thought
                              consensus per claim (log-odds pool)
```

An implementation maintains a **thought graph**: an append-only store of
thoughts in publish order, with validation on publish (Section 6), a
retraction index, and a subscriber list. Thoughts are never edited or
deleted; correction happens by publishing new thoughts (a challenge, a
retraction, a revised hypothesis). This makes the history auditable: every
consensus value can be traced to the exact thoughts that produced it.

## 4. Message model

### 4.1 Thought fields

Every thought, regardless of kind, has the following fields. The table matches
the reference `Thought` dataclass in `thought/protocol.py` exactly.

| Field        | Type                  | Required | Default | Meaning |
|--------------|-----------------------|----------|---------|---------|
| `id`         | string                | yes      | —       | Unique identifier within the graph. MUST be non-empty. |
| `author`     | string                | yes      | —       | Author label. MUST be non-empty. Unauthenticated in v1. |
| `kind`       | enum (Section 5)      | yes      | —       | One of `hypothesis`, `evidence`, `endorsement`, `challenge`, `retraction`. |
| `claim`      | string                | yes      | —       | The proposition. MUST be non-empty. Exact-string identity. |
| `confidence` | float, 0 < c < 1      | yes      | —       | Author's confidence. Endpoints 0 and 1 are forbidden (Section 6.2). |
| `parents`    | tuple of thought ids  | no       | `()`    | Thoughts this one was derived from. Each MUST already exist in the graph. |
| `target`     | thought id or null    | conditional | `null` | Required for endorsement/challenge/retraction; MUST be null for hypothesis/evidence. |
| `tick`       | integer ≥ 0           | no       | `0`     | Author-supplied logical time. |
| `note`       | string                | no       | `""`    | Free-text rationale (e.g. why a challenge was raised). |

Thoughts are **immutable** once constructed (the reference dataclass is
frozen). An implementation MUST NOT mutate a stored thought; all state change
is expressed by publishing further thoughts.

Identifiers: an implementation MAY accept caller-supplied ids and MUST reject
duplicates. If it generates ids, they need only be unique within the graph;
consumers MUST NOT depend on id format.

### 4.2 Validation summary

Construction MUST reject, with an error, any thought where:

- `id`, `author`, or `claim` is empty;
- `confidence` is not strictly between 0 and 1;
- `tick` is negative;
- kind is endorsement, challenge, or retraction and `target` is null;
- kind is hypothesis or evidence and `target` is set.

Publishing additionally MUST reject (Section 6): duplicate `id`, unknown
parent, unknown target, and a retraction whose author is not the target's
author.

## 5. Message types

### 5.1 Hypothesis

An agent's candidate answer to some question, with confidence.

| Field | Rule |
|-------|------|
| `kind` | `hypothesis` |
| `claim` | The candidate proposition, e.g. `"culprit:priya"`. |
| `confidence` | How strongly the author currently believes the claim. |
| `parents` | MAY name evidence or hypotheses it was derived from. |
| `target` | MUST be null. |

Hypotheses are pooled into consensus for their claim (Section 9).

### 5.2 Evidence

An observation or clue supporting a claim. Evidence differs from a hypothesis
in intent, not in pooling: both contribute to consensus with weight 1.0 in v1.
The distinction lets consumers (and humans reading a trace) tell "what I
conclude" apart from "what I observed", and lets a challenge target the
observation rather than the conclusion.

| Field | Rule |
|-------|------|
| `kind` | `evidence` |
| `claim` | The claim the evidence supports. |
| `confidence` | Reliability-weighted strength of the clue. |
| `parents` | MAY name thoughts it builds on; if a parent is retracted, this evidence goes stale (Section 7). |
| `target` | MUST be null. |

### 5.3 Endorsement

Agreement with another thought, raising its effective confidence
(Section 6.4). An endorsement does not itself enter the consensus pool; it
acts through its target.

| Field | Rule |
|-------|------|
| `kind` | `endorsement` |
| `claim` | SHOULD repeat the target's claim (for trace readability); not pooled. |
| `confidence` | Strength of agreement; its log-odds are added to the target's. A 0.5 endorsement is a no-op. |
| `target` | REQUIRED; MUST name an existing thought. |
| `parents` | MAY be used; rarely needed. |

### 5.4 Challenge

Disagreement with another thought, lowering its effective confidence
(Section 6.4). A challenge is not a veto and does not deactivate its target;
enough pooled support can outweigh it. The `note` field SHOULD state the
reason, because the reason is what lets the target's author decide to retract
rather than merely lose confidence.

| Field | Rule |
|-------|------|
| `kind` | `challenge` |
| `claim` | SHOULD repeat the target's claim; not pooled. |
| `confidence` | Strength of disagreement; its log-odds are subtracted from the target's. A 0.5 challenge is a no-op. |
| `target` | REQUIRED; MUST name an existing thought. |
| `note` | SHOULD explain the objection. |

### 5.5 Retraction

Withdrawal of the author's own earlier thought. This is the only message that
deactivates thoughts, and it propagates to dependents (Section 7).

| Field | Rule |
|-------|------|
| `kind` | `retraction` |
| `claim` | SHOULD repeat the target's claim; not pooled. |
| `confidence` | Carried for uniformity; does not affect pooling. Authors SHOULD use a high value to signal certainty of withdrawal, but implementations MUST NOT interpret it. |
| `target` | REQUIRED; MUST name an existing thought **by the same author**. |
| `note` | SHOULD explain why (e.g. "source log was fabricated"). |

An agent MUST NOT be able to retract another agent's thought; the graph
rejects it. Disagreement with someone else's thought is expressed as a
challenge, never a retraction.

## 6. Confidence algebra

All pooling happens in **log-odds** (logit) space. This is the standard
naive-Bayes-style update: independent evidence adds linearly in log-odds,
which keeps the pooled result inside (0, 1) without clipping and makes
neutrality exact.

### 6.1 Definitions

```
logit(p)   = ln(p / (1 - p))
sigmoid(x) = 1 / (1 + e^(-x))
```

`logit` and `sigmoid` are inverses. Implementations MUST clamp inputs to
`logit` into `[1e-9, 1 - 1e-9]` before computing, and MUST compute `sigmoid`
in a numerically stable way for large |x| (no overflow for x = ±1000).

Reference values:

| p    | logit(p) |
|------|----------|
| 0.5  | 0.0      |
| 0.6  | ≈ 0.405  |
| 0.7  | ≈ 0.847  |
| 0.8  | ≈ 1.386  |
| 0.9  | ≈ 2.197  |
| 0.1  | ≈ −2.197 |

### 6.2 Why confidence excludes 0 and 1

`logit(0)` and `logit(1)` are infinite: a single thought at confidence 1
could never be outweighed by any amount of contrary evidence, and one at 0
could never recover. Forbidding the endpoints keeps every thought
overridable, which is a protocol-level commitment to fallibility. An agent
that is "certain" uses 0.99, and can still be corrected.

### 6.3 Pooling: `combine`

```
combine(prior, contributions) =
    sigmoid( logit(prior) + Σ_i w_i · logit(c_i) )
```

where each contribution is a `(confidence, weight)` pair with `weight >= 0`.
A negative weight MUST be rejected. An empty contribution list returns the
prior unchanged.

Properties an implementation MUST preserve:

- **Neutrality.** A contribution at confidence 0.5 contributes exactly 0
  (logit 0.5 = 0) and changes nothing, at any weight.
- **Accumulation.** Two independent thoughts at 0.7 pool (from prior 0.5) to
  sigmoid(2 · 0.847) ≈ 0.845 — stronger than either alone, weaker than
  certainty.
- **Cancellation.** A thought at 0.7 and one at 0.3 cancel exactly, returning
  the prior.
- **Order independence.** Pooling is a sum; publish order does not affect the
  pooled value (it does affect the audit trace).

Weights exist so a deployment can discount a source class (e.g. weight 0.5
for unvetted agents); v1 consensus uses weight 1.0 for every thought.

### 6.4 Endorsement and challenge adjustments

For a single adjustment of strength `s >= 0`:

```
endorse_boost(c, s)      = sigmoid( logit(c) + s )
challenge_discount(c, s) = sigmoid( logit(c) − s )
```

Within the graph, the strength of an endorsement or challenge is the
log-odds of its own confidence. The **effective confidence** of a thought T
is:

```
effective(T) = sigmoid( logit(T.confidence)
                        + Σ logit(e.confidence)   for active endorsements e targeting T
                        − Σ logit(h.confidence)   for active challenges h targeting T )
```

with two special cases:

- If T is retracted, `effective(T) = 0.0` exactly. (This is a reporting
  value; retracted thoughts are excluded from pooling entirely, so the 0.0
  never enters a logit.)
- Inactive endorsements/challenges (themselves retracted, or stale via a
  retracted ancestor) do not adjust anything.

Note the asymmetry this creates deliberately: a challenge at confidence 0.5
is neutral, a challenge below 0.5 would *raise* the target's effective
confidence (subtracting a negative). Authors who mean "I disagree" MUST use
confidence above 0.5. Implementations MAY warn on sub-0.5 challenges but MUST
apply the algebra as written, so behaviour stays deterministic and auditable.

### 6.5 Determinism

Effective confidence and consensus are pure functions of the published
thought set. Two implementations given the same thoughts in the same order
MUST produce the same values (up to floating-point rounding).

## 7. Retraction propagation

Publishing a retraction R targeting thought T:

1. T is marked **retracted**. T remains in the graph and in the audit trace;
   it is never deleted.
2. Every **dependent** of T — every thought that has T as a parent,
   transitively — becomes **stale** (inactive). Staleness is derived, not
   stored per thought: a thought is active iff it is not retracted and none
   of its ancestors is retracted.
3. Retracted and stale thoughts are excluded from consensus pooling, from
   supporter/challenger counts, and from adjusting other thoughts'
   effective confidence.
4. Retraction is **irreversible** in v1. There is no un-retract message. An
   author who changes their mind publishes a fresh hypothesis; the old one
   stays retracted and its dependents stay stale. (This is intentional: it
   prevents flip-flopping from silently resurrecting a derivation chain that
   others may already have reacted to.)
5. Retracting an already-retracted thought, or a stale thought, is permitted
   by the algebra but pointless; implementations MAY accept it as a no-op
   record. Retracting another author's thought MUST be rejected.
6. A retraction does **not** cascade into further retractions. Dependents go
   stale; their authors decide whether to retract, revise, or republish
   without the retracted parent.

Worked propagation: evidence E2 declares parent E1. Hypothesis H declares
parent E2. If E1's author retracts E1, then E1 is retracted, E2 and H are
stale, and none of the three contributes to consensus — even though only E1
was explicitly withdrawn.

## 8. Subscription

An agent subscribes with a callback and receives each newly published thought:

```
unsubscribe = graph.subscribe(author, callback)   # callback(thought)
```

Rules:

- Subscribers are notified synchronously on publish, with the thought.
- An author is **not** notified of their own thoughts (they already know).
- `subscribe` returns an unsubscribe callable; after calling it, no further
  notifications are delivered to that callback.
- Notification order follows subscription order. A callback that raises
  SHOULD NOT prevent delivery to later subscribers or corrupt the graph; the
  reference implementation's exact exception behaviour is defined by its
  tests.
- Subscribers receive retractions like any other thought, which is how an
  agent learns that something it built on has gone stale.

Subscription in v1 is in-process only. There is no network delivery, no
replay-from-offset, and no filtering by claim or kind; a subscriber that
cares about one claim filters locally. A future transport version would need
all three.

## 9. Consensus

For a claim C, consensus is computed over **active** hypothesis and evidence
thoughts whose claim is exactly C:

```
consensus(C) = {
    claim:       C,
    confidence:  combine(0.5, [(effective(T), 1.0) for T in active supporters]),
    supporters:  count of those thoughts with effective(T) >= 0.5,
    challengers: count of active challenges targeting those thoughts,
    thoughts:    number of active hypothesis/evidence thoughts for C,
}
```

Rules and edge cases:

- The prior is 0.5 (neutral). A claim with **no** active thoughts has
  confidence exactly 0.5, supporters 0, challengers 0, thoughts 0. "No
  information" and "perfectly balanced information" both read as 0.5;
  consumers that must distinguish them check `thoughts`.
- Endorsements and challenges affect consensus only through effective
  confidence; they are not pooled directly.
- Retracted and stale thoughts never contribute, however confident they were.
- `claims()` returns the sorted list of distinct claims among active
  hypothesis/evidence thoughts — the set of propositions currently in play.
- A deployment MAY define a consensus *threshold* (the reference simulation
  uses pooled confidence ≥ 0.8) but the threshold is policy, not protocol.
  The protocol returns the number; what counts as "agreed" is up to the
  consumer.

Choosing between competing claims (e.g. candidate culprits) is likewise
consumer policy; the reference simulation picks the claim with the highest
consensus confidence.

## 10. Worked example

Five programmatic agents investigate which candidate is the culprit. Claims
are strings like `"culprit:priya"`. Ticks are omitted for brevity.

| # | Author | Kind | Claim | Conf. | Parents | Target | Note |
|---|--------|------|-------|-------|---------|--------|------|
| t1 | agent-a | hypothesis | culprit:priya | 0.62 | — | — | initial suspicion |
| t2 | agent-b | evidence | culprit:priya | 0.71 | t1 | — | badge log near scene |
| t3 | agent-c | hypothesis | culprit:jonas | 0.58 | — | — | alternative suspect |
| t4 | agent-d | evidence | culprit:priya | 0.66 | — | — | fibre match |
| t5 | agent-e | evidence | culprit:jonas | 0.55 | — | — | weak sighting |
| t6 | agent-b | challenge | culprit:jonas | 0.68 | — | t5 | sighting timestamp impossible |
| t7 | agent-d | endorsement | culprit:priya | 0.60 | — | t2 | log corroborated |

Effective confidences:

- t2: sigmoid(logit 0.71 + logit 0.60) = sigmoid(0.895 + 0.405) ≈ **0.786**
  (endorsement t7 applied).
- t5: sigmoid(logit 0.55 − logit 0.68) = sigmoid(0.201 − 0.754) ≈ **0.365**
  (challenge t6 applied). The challenged evidence now argues *against* its
  own claim in the pool, which is the intended semantics: a discredited clue
  is weak counter-evidence, not merely absent evidence.
- t1, t3, t4 unchanged: 0.62, 0.58, 0.66.

Consensus for `culprit:priya`: pool t1, t2, t4 from prior 0.5:

```
sigmoid(logit .62 + logit .786 + logit .66)
= sigmoid(0.489 + 1.300 + 0.663) = sigmoid(2.452) ≈ 0.921
supporters 3, challengers 0, thoughts 3
```

Consensus for `culprit:jonas`: pool t3, t5:

```
sigmoid(logit .58 + logit .365) = sigmoid(0.323 − 0.554) ≈ 0.443
supporters 1, challengers 1, thoughts 2
```

Now suppose agent-b discovers the badge log was misattributed and retracts
t2. t2 is retracted; t7 (endorsement of t2) no longer adjusts anything;
nothing declared t2 as a parent, so nothing else goes stale. Priya's
consensus becomes sigmoid(0.489 + 0.663) ≈ **0.760** — still leading, no
longer above a 0.8 threshold. The group can see *why* confidence dropped,
because the retraction and its note are in the trace.

## 11. Honest limits

These limits are part of the specification. An implementation or demo that
claims more than this is misrepresenting v1.

- **Programmatic agents, no LLM.** The reference agents are deterministic
  programs reacting to synthetic clues. Nothing in v1 involves a language
  model, natural-language reasoning, or learned behaviour. Claim and note
  strings are labels, not understood text.
- **Toy problems.** The reference simulation identifies a culprit among a
  handful of candidates from noisy synthetic clues. Results on it say
  nothing about performance on real investigative, scientific, or
  decision-making tasks.
- **Confidence is not calibrated probability.** A pooled 0.92 does not mean
  "right 92% of the time". Inputs are author-supplied weights; pooling
  assumes independence that real evidence rarely has (two thoughts derived
  from the same clue double-count it, parents notwithstanding — the algebra
  does not discount shared ancestry). Treat confidence as a relative score
  for ranking claims, not a probability.
- **No transport, identity, or authentication in v1.** Thoughts move
  in-process. Author strings are unauthenticated labels; anyone who can call
  `publish` can publish as anyone, including retracting "their" thoughts.
  There is no signing, no encryption, no access control, and no defence
  against a hostile participant beyond the algebra itself (Section 12).
- **Exact-string claims.** `"culprit:priya"` and `"Priya did it"` are
  different claims that never pool together. There is no semantic matching.
- **No persistence or replication.** The graph is an in-memory structure.
  Durability, merging divergent graphs, and conflict resolution are out of
  scope.
- **Unbounded growth.** Thoughts are never deleted. A long-running graph
  grows without limit; compaction would need a future version's rules for
  what may be forgotten without breaking retraction semantics.

## 12. Security considerations

v1 has no authentication, so most of these are considerations for anyone
deploying the model beyond a single trusted process, and honest statements
of what the algebra alone does and does not resist.

### 12.1 Thought spam

Nothing limits how many thoughts an author publishes. Because pooling is a
sum in log-odds, volume is influence: fifty copies of a 0.6 hypothesis pool
to sigmoid(50 · 0.405) ≈ 1.0. A deployment MUST rate-limit or weight by
author if authors are not fully trusted; the `weight` parameter of `combine`
exists for exactly this discounting, but v1 consensus uses weight 1.0 for
all. Deduplicating identical (author, claim, kind) thoughts is a reasonable
local policy, not a protocol rule.

### 12.2 Confidence inflation

An author can simply claim 0.99 on everything. The algebra cannot detect
lying about confidence; it can only let others challenge. Mitigations are
social/statistical, not cryptographic: track each author's historical
accuracy and discount their weight, or cap the per-author contribution to a
single claim's pool. Neither is in v1. Note that forbidding confidence 1.0
(Section 6.2) bounds, but does not prevent, inflation: 0.99 still contributes
logit ≈ 4.6, outweighing roughly five independent 0.71 thoughts.

### 12.3 Sybil authors

Author strings are free. One actor can present as fifty agents, each
endorsing the others, and the pool cannot tell this from fifty independent
agents agreeing — independence is assumed, never verified. Any deployment
with adversarial participants needs authenticated identities and a cost per
identity before pooled confidence means anything. In v1, treat consensus as
meaningful only within a set of agents you already trust to be distinct.

### 12.4 Retraction abuse

Retraction is author-only, which prevents direct sabotage of others'
thoughts, but two abuses remain. First, an author can retract strategically
*after* others have built on a thought, staling their work at a chosen
moment; the trace makes this visible, but nothing prevents it. Second,
without authentication, "author-only" is unenforceable: anyone can publish a
retraction under the victim's author string. Deployments MUST authenticate
authors before relying on retraction rules. Conversely, note what retraction
cannot do: it cannot erase history. The retracted thought and the retraction
both remain in the trace.

### 12.5 Echo chambers

Agents that mostly endorse each other and challenge outsiders will drive
their shared claim's pooled confidence up regardless of external evidence,
because endorsements add log-odds without adding information. The algebra
has no notion of "this endorsement was predictable, therefore worthless".
Consumers SHOULD look at supporter/challenger counts and author diversity
alongside pooled confidence, and simulation results SHOULD be read with the
knowledge that correlated agents violate the independence assumption
(Section 11). A challenge from outside the chamber still subtracts exactly
as much as an endorsement inside it adds, which is the protocol's only
counterweight.

### 12.6 Challenge flooding and griefing

Symmetric to spam: mass challenges can bury a true thought's effective
confidence. The same mitigations apply (rate limits, per-author weights,
authenticated identity). A thought's author can always publish fresh
evidence; challenges lower confidence but never deactivate, so recovery is
possible without anyone's permission.

### 12.7 Privacy

Thoughts, including notes, are visible to every subscriber. v1 has no
selective disclosure: publishing a thought reveals the claim, the confidence,
and the derivation parents to the whole graph. Do not publish thoughts whose
existence is itself sensitive.

## 13. Conformance

An implementation conforms to v1 if it:

1. enforces the field validation in Section 4.2;
2. rejects duplicate ids, unknown parents, unknown targets, and
   non-author retractions on publish;
3. computes effective confidence and consensus exactly as in Sections 6.4
   and 9, including neutrality at 0.5 and the no-active-thoughts case;
4. propagates retraction staleness transitively through parents
   (Section 7);
5. notifies subscribers on publish, excluding the author, and honours
   unsubscribe (Section 8).

The reference implementation's test suite (`tests/`) is the executable form
of these requirements.

## 14. Future work (non-normative)

Possible v2 directions, none of which exist today: a wire format and
transport; signed thoughts and authenticated authors; per-author trust
weighting in consensus; discounting pooled thoughts that share ancestors;
claim normalisation; graph persistence and merge; selective disclosure.
Each changes the security story materially and would need its own review.
