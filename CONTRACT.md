# Thought Protocol — Build Contract (binding)

GeltraxGT only. Python stdlib only. Programmatic agents, no LLM.
No backdating, no farming. Real PRs/issues only. MIT.

## Idea
Agents share reasoning, not just results. Thought traces are protocol messages:
hypotheses, evidence, endorsements, challenges, retractions. Other agents
subscribe, challenge, and build on thoughts; consensus emerges from pooled
confidence, and retractions propagate to everything derived from them.

## Message model (Slice A, exact)
thought/protocol.py:
- ThoughtKind enum (str): HYPOTHESIS, EVIDENCE, ENDORSEMENT, CHALLENGE, RETRACTION.
- Thought dataclass (frozen): id str, author str, kind ThoughtKind, claim str,
  confidence float in (0,1) exclusive, parents tuple[str,...] = (),
  target str|None = None (thought id this endorses/challenges/retracts),
  tick int = 0, note str = "". Validation in __post_init__: non-empty id/author/claim,
  0<confidence<1, tick>=0; ENDORSEMENT/CHALLENGE/RETRACTION require target;
  HYPOTHESIS/EVIDENCE must not set target. ValueError otherwise.
- make_thought(author, kind, claim, confidence, parents=(), target=None, tick=0,
  note="", id=None) -> Thought; generated id deterministic-ish unique (author+counter
  or uuid4 hex[:12] acceptable; tests must not depend on format).

thought/confidence.py:
- logit(p), sigmoid(x) numerically stable; clamp p to [1e-9, 1-1e-9].
- combine(prior, contributions) -> float: log-odds pooling,
  sigmoid(logit(prior) + sum(w_i * logit(c_i))) where contributions is an iterable
  of (confidence, weight) pairs; weight>=0 else ValueError. Empty -> prior.
  NOTE: a contribution at confidence 0.5 is neutral (logit 0).
- challenge_discount(confidence, strength) -> float: sigmoid(logit(c) - strength),
  strength>=0.
- endorse_boost(confidence, strength) -> float: sigmoid(logit(c) + strength).

thought/graph.py:
- ThoughtGraph: publish(thought) -> Thought (ValueError duplicate id, unknown
  parent, unknown target, retraction by non-author of target);
  get(id), all() -> tuple in publish order, children(id), dependents(id)
  (transitive via parents), is_retracted(id), active() (not retracted and no
  retracted ancestor), subscribe(author, callback) -> unsubscribe callable;
  subscribers notified on publish with the Thought (not for own thoughts? notify
  all except author). Retraction: publishing RETRACTION marks target retracted;
  dependents of a retracted thought become inactive (stale) automatically.
- effective_confidence(id) -> float: base confidence adjusted by active
  endorsements (+logit(conf) each) and challenges (-logit(conf) each) targeting it;
  retracted thought -> 0.0. Deterministic.
- consensus(claim) -> dict {claim, confidence, supporters, challengers, thoughts}:
  pool active HYPOTHESIS/EVIDENCE thoughts whose claim == claim: prior 0.5,
  contributions (effective_confidence, 1.0) each; supporters = count with
  effective>=0.5, challengers = active CHALLENGE thoughts targeting those thoughts.
  No active thoughts -> confidence 0.5, counts 0.
- claims() -> sorted list of distinct claims among active hypothesis/evidence.

## Simulation (Slice B)
thought/agents.py + thought/sim.py:
- Toy problem: identify the culprit among K candidates (default 6). Each trial a
  true culprit is drawn; each agent receives private noisy clues: evidence items
  pointing at candidates with reliability; some clues misleading.
- Modes: "isolated" (each agent decides alone; group answer = a designated agent?
  NO: report mean individual accuracy), "result" (agents share only final answer;
  majority vote, tie -> highest summed confidence), "thought" (agents publish
  hypothesis+evidence thoughts to a ThoughtGraph, may challenge thoughts whose
  claim contradicts strong own evidence, one agent may retract a thought after a
  challenge in poisoned scenario; group answer = claim with highest consensus
  confidence). Also scenario param: "standard" | "poisoned" (one agent confidently
  pushes a wrong candidate with strong fabricated evidence; in thought mode others
  challenge it and it retracts; in result mode it just votes wrong confidently).
- run_simulation(seed=42, trials=200, n_agents=5, n_candidates=6, mode="thought",
  scenario="standard") -> dict {mode, scenario, trials, accuracy, mean_rounds,
  mean_messages, consensus_rate}. Deterministic per seed. Rounds: isolated=1,
  result=2, thought = publish round + challenge round (+retract round if any).
  consensus_rate: fraction trials where top claim confidence >= 0.8 (thought) /
  vote share >= 0.8 (result) / individual conf>=0.8 mean (isolated). Define exactly
  in code docstring; README must state definitions.
- thought/cli.py: python3 -m thought.cli demo|bench ; demo prints one trial trace
  (thoughts published/challenged/retracted + consensus), bench prints table JSON.
  Exit 0 ok, 2 usage, 1 error.
- benchmarks/bench.py: runs 3 modes x 2 scenarios, writes benchmarks/results.json,
  prints table. Deterministic seed 42, trials>=300.

## Spec + demo (Slice C)
- SPEC.md RFC-style: message types + field tables, confidence algebra (log-odds),
  retraction propagation rules, subscription, consensus, security considerations
  (thought spam, confidence inflation, Sybil authors, retraction abuse), honest
  limits (programmatic agents, toy problems, no LLM, no transport/auth in v1).
- web/index.html + web/thought.css + web/thought.js: self-contained, no external
  resources; agents as nodes, thoughts flying between them (hypothesis/evidence/
  challenge/retraction visually distinct + labelled in words), confidence bars per
  candidate converging to consensus, poisoned-agent scenario toggle, loading state,
  reduced-motion + keyboard support, honest label: simulation mirroring protocol
  rules, programmatic agents, no LLM.
- tests/test_web_contract.py: files exist, no external URLs, labels present.

## Ownership
- Slice A (issue #1): thought/protocol.py, thought/confidence.py, thought/graph.py,
  tests/test_protocol.py, tests/test_confidence.py, tests/test_graph.py
- Slice B (issue #2): thought/agents.py, thought/sim.py, thought/cli.py,
  benchmarks/bench.py, tests/test_sim.py. Depends only on Slice A API above.
- Slice C (issue #3): SPEC.md, web/*, tests/test_web_contract.py
- Integration (coordinator): README.md, index.html, benchmarks/results.json,
  docs/screenshots/*, favicon. Workers do not edit README/index.html.

## Workflow
Clone https://github.com/GeltraxGT/thought-protocol.git to your assigned dir.
Branch slice-a|slice-b|slice-c. git config user.name GeltraxGT,
user.email 88043201+GeltraxGT@users.noreply.github.com.
Commit, push branch via: python3 ~/workspace/ci-healer-tools/api_push.py <clone> <branch> thought-protocol
Create PR via API (sys.path custom-connectors bin; from backfill import api;
POST /repos/GeltraxGT/thought-protocol/pulls). PR body: Closes #N, summary, tests.
Do NOT merge your own PR. Coordinator merges after green CI.
Never read/print/commit credentials. Plain git push never works for GT; use api_push.
