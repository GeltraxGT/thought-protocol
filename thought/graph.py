"""The thought graph: publication, subscription, retraction, consensus.

A :class:`ThoughtGraph` is an append-only log of thoughts. Publishing a
RETRACTION marks its target retracted; every thought that (transitively)
builds on a retracted thought via ``parents`` becomes inactive (stale)
automatically. Retraction is monotonic: retracting a retraction does not
resurrect its target.

Effective confidence adjusts a thought's base confidence by the active
endorsements and challenges targeting it, in log-odds space. Consensus pools
the effective confidences of the active hypothesis/evidence thoughts that
share a claim, starting from a neutral 0.5 prior.
"""

from __future__ import annotations

from typing import Callable

from thought.confidence import combine, logit, sigmoid
from thought.protocol import Thought, ThoughtKind

__all__ = ["ThoughtGraph"]

_POOLED_KINDS = frozenset({ThoughtKind.HYPOTHESIS, ThoughtKind.EVIDENCE})


class ThoughtGraph:
    """An append-only graph of published thoughts."""

    def __init__(self) -> None:
        self._thoughts: dict[str, Thought] = {}
        self._order: list[str] = []
        self._retracted: set[str] = set()
        # (author, callback) pairs in subscription order. Each subscribe()
        # call appends one entry; its unsubscribe removes exactly that entry.
        self._subscribers: list[tuple[str, Callable[[Thought], None]]] = []

    # ------------------------------------------------------------------ #
    # Publication
    # ------------------------------------------------------------------ #

    def publish(self, thought: Thought) -> Thought:
        """Publish ``thought`` and notify subscribers (except its author).

        Returns the published thought.

        Raises:
            ValueError: On duplicate id, unknown parent, unknown target, or
                a retraction by someone other than the target's author.
        """
        if thought.id in self._thoughts:
            raise ValueError(f"duplicate thought id: {thought.id!r}")
        for parent in thought.parents:
            if parent not in self._thoughts:
                raise ValueError(f"unknown parent thought: {parent!r}")
        if thought.target is not None and thought.target not in self._thoughts:
            raise ValueError(f"unknown target thought: {thought.target!r}")
        if thought.kind is ThoughtKind.RETRACTION:
            target = self._thoughts[thought.target]  # type: ignore[index]
            if thought.author != target.author:
                raise ValueError(
                    "only the target's author may retract it "
                    f"(target author {target.author!r}, got {thought.author!r})"
                )

        self._thoughts[thought.id] = thought
        self._order.append(thought.id)
        if thought.kind is ThoughtKind.RETRACTION:
            self._retracted.add(thought.target)  # type: ignore[arg-type]

        # Notify a snapshot so callbacks may subscribe/unsubscribe safely.
        # Callback exceptions propagate to the publisher; the thought stays
        # published.
        for author, callback in list(self._subscribers):
            if author != thought.author:
                callback(thought)
        return thought

    def subscribe(
        self, author: str, callback: Callable[[Thought], None]
    ) -> Callable[[], None]:
        """Subscribe ``author`` to thoughts published by other authors.

        ``callback`` is called with each newly published :class:`Thought`
        whose author differs from ``author``. Returns an unsubscribe
        callable; calling it more than once is harmless.
        """
        if not isinstance(author, str) or not author.strip():
            raise ValueError(f"author must be a non-empty string, got {author!r}")
        if not callable(callback):
            raise ValueError(f"callback must be callable, got {callback!r}")
        entry = (author, callback)
        self._subscribers.append(entry)

        def unsubscribe() -> None:
            try:
                self._subscribers.remove(entry)
            except ValueError:
                pass  # already unsubscribed

        return unsubscribe

    # ------------------------------------------------------------------ #
    # Lookup and structure
    # ------------------------------------------------------------------ #

    def get(self, thought_id: str) -> Thought:
        """Return the thought with ``thought_id``.

        Raises:
            KeyError: If no such thought has been published.
        """
        try:
            return self._thoughts[thought_id]
        except KeyError:
            raise KeyError(f"unknown thought: {thought_id!r}") from None

    def all(self) -> tuple[Thought, ...]:
        """All published thoughts, in publish order."""
        return tuple(self._thoughts[tid] for tid in self._order)

    def children(self, thought_id: str) -> tuple[Thought, ...]:
        """Thoughts that directly name ``thought_id`` as a parent,
        in publish order."""
        self.get(thought_id)
        return tuple(t for t in self.all() if thought_id in t.parents)

    def dependents(self, thought_id: str) -> tuple[Thought, ...]:
        """All transitive dependents of ``thought_id`` via ``parents``,
        in publish order (excluding the thought itself)."""
        self.get(thought_id)
        found: set[str] = set()
        frontier = [thought_id]
        while frontier:
            current = frontier.pop()
            for child in self.children(current):
                if child.id not in found:
                    found.add(child.id)
                    frontier.append(child.id)
        return tuple(t for t in self.all() if t.id in found)

    # ------------------------------------------------------------------ #
    # Retraction and activity
    # ------------------------------------------------------------------ #

    def is_retracted(self, thought_id: str) -> bool:
        """True if a RETRACTION targeting ``thought_id`` has been published."""
        self.get(thought_id)
        return thought_id in self._retracted

    def _has_retracted_ancestor(self, thought: Thought) -> bool:
        seen: set[str] = set()
        stack = list(thought.parents)
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in self._retracted:
                return True
            stack.extend(self._thoughts[current].parents)
        return False

    def _is_active(self, thought: Thought) -> bool:
        return (
            thought.id not in self._retracted
            and not self._has_retracted_ancestor(thought)
        )

    def active(self) -> tuple[Thought, ...]:
        """Thoughts that are not retracted and have no retracted ancestor,
        in publish order."""
        return tuple(t for t in self.all() if self._is_active(t))

    # ------------------------------------------------------------------ #
    # Confidence and consensus
    # ------------------------------------------------------------------ #

    def effective_confidence(self, thought_id: str) -> float:
        """Base confidence adjusted by active endorsements and challenges.

        ``sigmoid(logit(base) + sum(logit(e.confidence)) for active
        endorsements e targeting it - sum(logit(c.confidence)) for active
        challenges c targeting it)``. A retracted thought has effective
        confidence 0.0.
        """
        thought = self.get(thought_id)
        if thought_id in self._retracted:
            return 0.0
        total = logit(thought.confidence)
        for other in self.all():
            if other.target != thought_id or not self._is_active(other):
                continue
            if other.kind is ThoughtKind.ENDORSEMENT:
                total += logit(other.confidence)
            elif other.kind is ThoughtKind.CHALLENGE:
                total -= logit(other.confidence)
        return sigmoid(total)

    def consensus(self, claim: str) -> dict:
        """Pooled consensus for ``claim``.

        Pools the active HYPOTHESIS/EVIDENCE thoughts whose claim equals
        ``claim`` from a neutral 0.5 prior, each contributing its effective
        confidence with weight 1.0. Returns a dict with keys:

        - ``claim``: the claim asked about.
        - ``confidence``: pooled confidence (0.5 when nothing is pooled).
        - ``supporters``: pooled thoughts with effective confidence >= 0.5.
        - ``challengers``: active CHALLENGE thoughts targeting pooled
          thoughts.
        - ``thoughts``: number of pooled thoughts.
        """
        pooled = [
            t
            for t in self.active()
            if t.kind in _POOLED_KINDS and t.claim == claim
        ]
        if not pooled:
            return {
                "claim": claim,
                "confidence": 0.5,
                "supporters": 0,
                "challengers": 0,
                "thoughts": 0,
            }
        effective = [self.effective_confidence(t.id) for t in pooled]
        pooled_ids = {t.id for t in pooled}
        challengers = sum(
            1
            for t in self.active()
            if t.kind is ThoughtKind.CHALLENGE and t.target in pooled_ids
        )
        return {
            "claim": claim,
            "confidence": combine(0.5, [(e, 1.0) for e in effective]),
            "supporters": sum(1 for e in effective if e >= 0.5),
            "challengers": challengers,
            "thoughts": len(pooled),
        }

    def claims(self) -> list[str]:
        """Sorted distinct claims among active hypothesis/evidence thoughts."""
        return sorted(
            {t.claim for t in self.active() if t.kind in _POOLED_KINDS}
        )
