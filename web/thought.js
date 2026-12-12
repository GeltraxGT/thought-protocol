"use strict";
/* Thought Protocol demo.
   Simulation mirroring the protocol rules in SPEC.md — programmatic agents,
   no LLM. Deterministic scripted scenarios (seed 42): no randomness, so
   every run and screenshot is identical. No external resources. */

/* ---------- confidence algebra (SPEC section 6) ---------- */
function logit(p) {
  const c = Math.min(1 - 1e-9, Math.max(1e-9, p));
  return Math.log(c / (1 - c));
}
function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}
function combine(prior, contributions) {
  let total = logit(prior);
  for (const [confidence, weight] of contributions) total += weight * logit(confidence);
  return sigmoid(total);
}

/* ---------- cast ---------- */
const CANDIDATES = ["Mira", "Jonas", "Priya", "Tomas", "Wren", "Okafor"];
const AGENTS = [
  { id: "agent-a", name: "Agent A", sub: "badge logs", x: 118, y: 82 },
  { id: "agent-b", name: "Agent B", sub: "camera stills", x: 642, y: 82 },
  { id: "agent-c", name: "Agent C", sub: "interviews", x: 664, y: 336 },
  { id: "agent-d", name: "Agent D", sub: "forensics", x: 380, y: 458 },
  { id: "agent-e", name: "Agent E", sub: "tip line", x: 96, y: 336 },
];
const BOARD = { x: 380, y: 260 };
const CONSENSUS_THRESHOLD = 0.8;

/* ---------- deterministic scenarios ----------
   Each event is one protocol message. claim = candidate name.
   parents/target reference earlier event ids, exactly as in SPEC.md. */
const SCENARIOS = {
  standard: [
    { id: "t1", author: "agent-a", kind: "hypothesis", claim: "Priya", confidence: 0.62, parents: [], target: null,
      note: "initial suspicion from badge log" },
    { id: "t2", author: "agent-b", kind: "evidence", claim: "Priya", confidence: 0.71, parents: ["t1"], target: null,
      note: "camera still matches Priya near the scene" },
    { id: "t3", author: "agent-c", kind: "hypothesis", claim: "Jonas", confidence: 0.58, parents: [], target: null,
      note: "interview puts Jonas nearby" },
    { id: "t4", author: "agent-d", kind: "evidence", claim: "Priya", confidence: 0.66, parents: [], target: null,
      note: "fibre match on Priya's coat" },
    { id: "t5", author: "agent-e", kind: "evidence", claim: "Jonas", confidence: 0.55, parents: [], target: null,
      note: "weak tip-line sighting of Jonas" },
    { id: "t6", author: "agent-b", kind: "challenge", claim: "Jonas", confidence: 0.68, parents: [], target: "t5",
      note: "sighting timestamp is impossible — Jonas was on camera elsewhere" },
    { id: "t7", author: "agent-d", kind: "endorsement", claim: "Priya", confidence: 0.60, parents: [], target: "t2",
      note: "forensics corroborates the camera still" },
    { id: "t8", author: "agent-e", kind: "hypothesis", claim: "Priya", confidence: 0.64, parents: ["t2"], target: null,
      note: "revises after seeing the challenged sighting fall apart" },
    { id: "t9", author: "agent-c", kind: "evidence", claim: "Priya", confidence: 0.69, parents: ["t2"], target: null,
      note: "witness now confirms Priya's timeline gap" },
    { id: "t10", author: "agent-a", kind: "endorsement", claim: "Priya", confidence: 0.58, parents: [], target: "t9",
      note: "badge log agrees with the witness timeline" },
  ],
  poisoned: [
    { id: "t1", author: "agent-e", kind: "hypothesis", claim: "Tomas", confidence: 0.88, parents: [], target: null,
      note: "confident tip: Tomas did it (fabricated)" },
    { id: "t2", author: "agent-e", kind: "evidence", claim: "Tomas", confidence: 0.93, parents: ["t1"], target: null,
      note: "doctored access log naming Tomas (fabricated)" },
    { id: "t3", author: "agent-a", kind: "hypothesis", claim: "Priya", confidence: 0.62, parents: [], target: null,
      note: "badge log points at Priya instead" },
    { id: "t4", author: "agent-b", kind: "evidence", claim: "Priya", confidence: 0.71, parents: ["t3"], target: null,
      note: "camera still matches Priya near the scene" },
    { id: "t5", author: "agent-c", kind: "hypothesis", claim: "Jonas", confidence: 0.57, parents: [], target: null,
      note: "interview puts Jonas nearby" },
    { id: "t6", author: "agent-d", kind: "evidence", claim: "Priya", confidence: 0.66, parents: [], target: null,
      note: "fibre match on Priya's coat" },
    { id: "t7", author: "agent-a", kind: "challenge", claim: "Tomas", confidence: 0.74, parents: [], target: "t2",
      note: "access log timestamp predates the building opening — impossible" },
    { id: "t8", author: "agent-b", kind: "challenge", claim: "Tomas", confidence: 0.70, parents: [], target: "t1",
      note: "no camera still shows Tomas anywhere near the scene" },
    { id: "t9", author: "agent-d", kind: "challenge", claim: "Tomas", confidence: 0.68, parents: [], target: "t2",
      note: "log file metadata shows it was edited after the fact" },
    { id: "t10", author: "agent-e", kind: "retraction", claim: "Tomas", confidence: 0.95, parents: [], target: "t1",
      note: "withdrawing the Tomas hypothesis — the log was fabricated; its dependent evidence goes stale" },
    { id: "t11", author: "agent-e", kind: "hypothesis", claim: "Priya", confidence: 0.60, parents: ["t4"], target: null,
      note: "revised view, building on the camera evidence" },
    { id: "t12", author: "agent-c", kind: "endorsement", claim: "Priya", confidence: 0.62, parents: [], target: "t4",
      note: "witness account corroborates the camera still" },
  ],
};

/* ---------- graph state (SPEC sections 6-9) ---------- */
let scenarioName = "standard";
let published = [];        // thoughts published so far, in order
let retracted = new Set(); // ids retracted by their author
let stepIndex = 0;
let playing = false;
let animating = false;
let playTimer = null;

const byId = (id) => published.find((t) => t.id === id);
const agentById = (id) => AGENTS.find((a) => a.id === id);

function isActive(thought, seen) {
  if (retracted.has(thought.id)) return false;
  seen = seen || new Set();
  for (const parentId of thought.parents) {
    if (seen.has(parentId)) continue;
    seen.add(parentId);
    const parent = byId(parentId);
    if (parent && !isActive(parent, seen)) return false;
  }
  return true;
}

function effectiveConfidence(thought) {
  if (retracted.has(thought.id)) return 0.0;
  let total = logit(thought.confidence);
  for (const other of published) {
    if (other.target !== thought.id || !isActive(other)) continue;
    if (other.kind === "endorsement") total += logit(other.confidence);
    if (other.kind === "challenge") total -= logit(other.confidence);
  }
  return sigmoid(total);
}

function consensusFor(claim) {
  const pool = published.filter(
    (t) => t.claim === claim && (t.kind === "hypothesis" || t.kind === "evidence") && isActive(t)
  );
  const contributions = pool.map((t) => [effectiveConfidence(t), 1.0]);
  const challengers = published.filter(
    (t) => t.kind === "challenge" && isActive(t) && pool.some((p) => p.id === t.target)
  ).length;
  return {
    claim,
    confidence: pool.length ? combine(0.5, contributions) : 0.5,
    supporters: pool.filter((t) => effectiveConfidence(t) >= 0.5).length,
    challengers,
    thoughts: pool.length,
  };
}

/* ---------- rendering ---------- */
const $ = (id) => document.getElementById(id);
function svgEl(tag, attrs) {
  /* Namespace taken from the inline <svg> element itself: no external
     references anywhere in this demo, not even as strings. */
  const el = document.createElementNS($("stage").namespaceURI, tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  return el;
}
const reducedMotion = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function renderStage() {
  const links = $("links"), board = $("board"), agents = $("agents");
  links.textContent = ""; board.textContent = ""; agents.textContent = "";
  for (const agent of AGENTS) {
    links.appendChild(svgEl("line", { x1: agent.x, y1: agent.y, x2: BOARD.x, y2: BOARD.y, "class": "link" }));
  }
  board.appendChild(svgEl("rect", { x: 262, y: 158, width: 236, height: 204, rx: 12, "class": "board-box" }));
  const title = svgEl("text", { x: BOARD.x, y: 188, "class": "board-title" });
  title.textContent = "CANDIDATE BOARD";
  board.appendChild(title);
  CANDIDATES.forEach((name, i) => {
    const row = svgEl("text", { x: 286, y: 218 + i * 24, "class": "board-row", id: "board-" + name });
    row.textContent = name + " — 50%";
    board.appendChild(row);
  });
  for (const agent of AGENTS) {
    const g = svgEl("g", { "class": "agent-node", id: "node-" + agent.id });
    if (scenarioName === "poisoned" && agent.id === "agent-e") g.classList.add("poisoned");
    g.appendChild(svgEl("circle", { cx: agent.x, cy: agent.y, r: 44 }));
    const name = svgEl("text", { x: agent.x, y: agent.y - 2 });
    name.textContent = agent.name;
    const sub = svgEl("text", { x: agent.x, y: agent.y + 16, "class": "sub" });
    sub.textContent = scenarioName === "poisoned" && agent.id === "agent-e" ? "POISONED" : agent.sub;
    g.appendChild(name); g.appendChild(sub);
    agents.appendChild(g);
  }
}

function renderBars() {
  const results = CANDIDATES.map(consensusFor);
  const leader = results.reduce((a, b) => (b.confidence > a.confidence ? b : a));
  const wrap = $("bars");
  wrap.textContent = "";
  for (const r of results) {
    const pct = Math.round(r.confidence * 100);
    const isLeader = r.claim === leader.claim && r.thoughts > 0;
    const isConsensus = r.confidence >= CONSENSUS_THRESHOLD && r.thoughts > 0;
    const row = document.createElement("div");
    row.className = "bar-row" + (isLeader ? " leader" : "") + (isConsensus ? " consensus-row" : "");
    const meta = r.thoughts === 0
      ? "no active thoughts — neutral"
      : r.thoughts + " thought" + (r.thoughts === 1 ? "" : "s") + " · " +
        r.supporters + " supporter" + (r.supporters === 1 ? "" : "s") + " · " +
        r.challengers + " challenger" + (r.challengers === 1 ? "" : "s");
    const tags = (isLeader ? " ▲ leading" : "") + (isConsensus ? " ✓ consensus ≥80%" : "");
    row.innerHTML =
      '<div class="bar-head"><span class="bar-name"></span>' +
      '<span><strong class="bar-pct"></strong> <span class="bar-meta"></span></span></div>' +
      '<div class="bar-track" role="img"><div class="bar-fill"></div>' +
      '<div class="bar-neutral"></div><div class="bar-threshold"></div></div>';
    row.querySelector(".bar-name").textContent = r.claim + tags;
    row.querySelector(".bar-pct").textContent = pct + "%";
    row.querySelector(".bar-meta").textContent = "(" + meta + ")";
    row.querySelector(".bar-fill").style.width = pct + "%";
    row.querySelector(".bar-track").setAttribute(
      "aria-label", r.claim + " pooled confidence " + pct + " percent, " + meta);
    wrap.appendChild(row);
    const boardRow = $("board-" + r.claim);
    if (boardRow) {
      boardRow.textContent = (isLeader ? "▲ " : "  ") + r.claim + " — " + pct + "%" + (isConsensus ? " ✓" : "");
      boardRow.setAttribute("class", "board-row" + (isLeader ? " leader" : ""));
    }
  }
  const scale = document.createElement("div");
  scale.className = "bar-scale";
  scale.innerHTML = "<span>0%</span><span>50% neutral</span><span>80% consensus</span><span>100%</span>";
  wrap.appendChild(scale);

  const status = $("consensus-status");
  if (published.length === 0) {
    status.textContent = "No consensus yet — no thoughts published.";
    status.className = "consensus";
  } else if (leader.confidence >= CONSENSUS_THRESHOLD && leader.thoughts > 0) {
    status.textContent = "✓ Consensus reached: " + leader.claim + " at " +
      Math.round(leader.confidence * 100) + "% pooled confidence (threshold 80%).";
    status.className = "consensus reached";
  } else {
    status.textContent = "No consensus yet — leading candidate is " + leader.claim +
      " at " + Math.round(leader.confidence * 100) + "% (threshold 80%).";
    status.className = "consensus";
  }
}

function describeThought(t) {
  const author = agentById(t.author).name;
  const target = t.target ? byId(t.target) : null;
  const targetText = target
    ? " → " + target.kind + " " + target.id + " by " + agentById(target.author).name
    : "";
  const parentsText = t.parents.length ? " (builds on " + t.parents.join(", ") + ")" : "";
  return author + " publishes " + t.kind + " " + t.id + ": “" + t.claim + "” at " +
    Math.round(t.confidence * 100) + "% confidence" + targetText + parentsText + " — " + t.note + ".";
}

function appendLog(t) {
  $("log-empty").hidden = true;
  const li = document.createElement("li");
  li.id = "log-" + t.id;
  const tag = document.createElement("span");
  tag.className = "kind-tag kind-" + t.kind;
  tag.textContent = t.kind;
  const text = document.createElement("span");
  text.className = "claim-text";
  text.textContent = describeThought(t);
  const status = document.createElement("span");
  status.className = "stale-note";
  status.id = "log-status-" + t.id;
  li.appendChild(tag); li.appendChild(text); li.appendChild(status);
  $("log").appendChild(li);
}

function refreshLogStatuses() {
  for (const t of published) {
    const li = $("log-" + t.id), status = $("log-status-" + t.id);
    if (!li || !status) continue;
    if (retracted.has(t.id)) {
      li.classList.add("retracted-entry");
      status.textContent = " [RETRACTED by its author — excluded from pooling]";
    } else if (!isActive(t)) {
      li.classList.add("retracted-entry");
      status.textContent = " [STALE — a parent was retracted, so this is excluded from pooling]";
    } else {
      li.classList.remove("retracted-entry");
      status.textContent = "";
    }
  }
}

function renderProgress() {
  const total = SCENARIOS[scenarioName].length;
  $("progress").textContent = stepIndex >= total
    ? "Step " + stepIndex + " of " + total + " — scenario complete. Reset to run it again."
    : "Step " + stepIndex + " of " + total + " — next: " +
      SCENARIOS[scenarioName][stepIndex].kind + " from " +
      agentById(SCENARIOS[scenarioName][stepIndex].author).name + ".";
  $("btn-step").disabled = animating || stepIndex >= total;
  $("btn-play").disabled = stepIndex >= total && !playing;
  $("btn-play").textContent = playing ? "Pause" : "Play";
  $("btn-play").setAttribute("aria-pressed", String(playing));
}

/* ---------- packet animation ---------- */
function packetShape(kind) {
  if (kind === "hypothesis") return svgEl("circle", { r: 11, "class": "shape-hypothesis" });
  if (kind === "evidence") return svgEl("rect", { x: -10, y: -10, width: 20, height: 20, "class": "shape-evidence" });
  if (kind === "endorsement") return svgEl("polygon", { points: "0,-13 12,9 -12,9", "class": "shape-endorsement" });
  if (kind === "challenge") return svgEl("polygon", { points: "0,-13 12,0 0,13 -12,0", "class": "shape-challenge" });
  const g = svgEl("g", { "class": "shape-retraction" });
  for (const d of ["M-10,-10 L10,10", "M10,-10 L-10,10"]) {
    g.appendChild(svgEl("path", { d, stroke: "#b91c1c", "stroke-width": 5, "stroke-linecap": "round", fill: "none" }));
  }
  return g;
}

function flyPacket(thought, done) {
  const from = agentById(thought.author);
  let to = BOARD;
  if (thought.target) {
    const target = byId(thought.target);
    if (target) to = agentById(target.author);
  }
  const g = svgEl("g", { "class": "packet" });
  g.appendChild(packetShape(thought.kind));
  const label = svgEl("text", { y: -20, "text-anchor": "middle", "class": "label-" + thought.kind });
  label.textContent = thought.kind.toUpperCase() + " · " + thought.claim;
  g.appendChild(label);
  $("packets").appendChild(g);
  const node = $("node-" + thought.author);
  if (node) node.classList.add("active");

  const duration = 780;
  const start = performance.now();
  const midX = (from.x + to.x) / 2, midY = (from.y + to.y) / 2 - 46;
  function frame(now) {
    const raw = Math.min(1, (now - start) / duration);
    const t = raw < 0.5 ? 2 * raw * raw : 1 - Math.pow(-2 * raw + 2, 2) / 2;
    const x = (1 - t) * (1 - t) * from.x + 2 * (1 - t) * t * midX + t * t * to.x;
    const y = (1 - t) * (1 - t) * from.y + 2 * (1 - t) * t * midY + t * t * to.y;
    g.setAttribute("transform", "translate(" + x.toFixed(1) + "," + y.toFixed(1) + ")");
    if (raw < 1) requestAnimationFrame(frame);
    else {
      g.remove();
      if (node) node.classList.remove("active");
      done();
    }
  }
  requestAnimationFrame(frame);
}

/* ---------- stepping ---------- */
function commit(thought) {
  published.push(thought);
  if (thought.kind === "retraction" && thought.target) retracted.add(thought.target);
  stepIndex += 1;
  appendLog(thought);
  refreshLogStatuses();
  renderBars();
  animating = false;
  renderProgress();
  if (playing) {
    if (stepIndex >= SCENARIOS[scenarioName].length) stopPlay();
    else playTimer = setTimeout(step, reducedMotion() ? 650 : 480);
  }
}

function step() {
  const events = SCENARIOS[scenarioName];
  if (animating || stepIndex >= events.length) { stopPlay(); renderProgress(); return; }
  const thought = events[stepIndex];
  if (reducedMotion()) { commit(thought); return; }
  animating = true;
  renderProgress();
  flyPacket(thought, () => commit(thought));
}

function stopPlay() {
  playing = false;
  if (playTimer) { clearTimeout(playTimer); playTimer = null; }
}

function reset(name) {
  stopPlay();
  scenarioName = name;
  published = [];
  retracted = new Set();
  stepIndex = 0;
  animating = false;
  $("packets").textContent = "";
  $("log").textContent = "";
  $("log-empty").hidden = false;
  renderStage();
  renderBars();
  renderProgress();
}

/* ---------- wiring ---------- */
function init() {
  $("btn-step").addEventListener("click", () => { stopPlay(); step(); renderProgress(); });
  $("btn-play").addEventListener("click", () => {
    if (playing) { stopPlay(); renderProgress(); return; }
    if (stepIndex >= SCENARIOS[scenarioName].length) reset(scenarioName);
    playing = true;
    renderProgress();
    step();
  });
  $("btn-reset").addEventListener("click", () => reset(scenarioName));
  for (const radio of document.querySelectorAll('input[name="scenario"]')) {
    radio.addEventListener("change", () => reset(radio.value));
  }
  reset("standard");
  /* Loading state first, then reveal the ready simulation. */
  setTimeout(() => {
    $("loading").hidden = true;
    $("app").hidden = false;
  }, reducedMotion() ? 60 : 380);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
