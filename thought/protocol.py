"""Message model for the Thought Protocol.

Agents share reasoning, not just results. A :class:`Thought` is one protocol
message: a hypothesis, a piece of evidence, an endorsement, a challenge, or a
retraction. Thoughts may name ``parents`` (thoughts they build on) and, for
endorsements / challenges / retractions, a ``target`` thought they act on.

This module defines the wire-level value object only; pooling and graph
semantics live in :mod:`thought.confidence` and :mod:`thought.graph`.
"""

from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass
from enum import Enum

__all__ = ["ThoughtKind", "Thought", "make_thought"]


class ThoughtKind(str, Enum):
    """The kind of a thought message."""

    HYPOTHESIS = "hypothesis"
    EVIDENCE = "evidence"
    ENDORSEMENT = "endorsement"
    CHALLENGE = "challenge"
    RETRACTION = "retraction"


#: Kinds that must name a target thought.
_TARGETED_KINDS = frozenset(
    {ThoughtKind.ENDORSEMENT, ThoughtKind.CHALLENGE, ThoughtKind.RETRACTION}
)

_counter = itertools.count(1)


def _require_non_empty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class Thought:
    """One immutable thought message.

    Fields:
        id: Unique thought id (non-empty).
        author: Author identifier (non-empty).
        kind: A :class:`ThoughtKind` (its string value is also accepted and
            coerced).
        claim: The claim this thought is about (non-empty). For endorsements,
            challenges and retractions this is typically the target's claim.
        confidence: Author's confidence, strictly between 0 and 1.
        parents: Ids of thoughts this thought builds on.
        target: Id of the thought this endorses / challenges / retracts.
            Required for ENDORSEMENT / CHALLENGE / RETRACTION; forbidden for
            HYPOTHESIS / EVIDENCE.
        tick: Logical clock value, ``>= 0``.
        note: Free-form human-readable note.

    Raises:
        ValueError: If any field fails validation.
    """

    id: str
    author: str
    kind: ThoughtKind
    claim: str
    confidence: float
    parents: tuple[str, ...] = ()
    target: str | None = None
    tick: int = 0
    note: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.author, "author")
        _require_non_empty_str(self.claim, "claim")

        kind = self.kind
        if isinstance(kind, str) and not isinstance(kind, ThoughtKind):
            try:
                kind = ThoughtKind(kind)
            except ValueError:
                raise ValueError(f"unknown thought kind: {self.kind!r}") from None
            object.__setattr__(self, "kind", kind)
        if not isinstance(kind, ThoughtKind):
            raise ValueError(f"kind must be a ThoughtKind, got {self.kind!r}")

        confidence = self.confidence
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(
                f"confidence must be a number in (0, 1), got {confidence!r}"
            )
        # NaN fails both comparisons, so this also rejects NaN.
        if not 0.0 < float(confidence) < 1.0:
            raise ValueError(
                f"confidence must be in (0, 1) exclusive, got {confidence!r}"
            )
        object.__setattr__(self, "confidence", float(confidence))

        parents = self.parents
        if isinstance(parents, str) or not hasattr(parents, "__iter__"):
            raise ValueError(
                f"parents must be an iterable of thought ids, got {parents!r}"
            )
        parents_tuple = tuple(parents)
        for parent in parents_tuple:
            _require_non_empty_str(parent, "parent id")
        object.__setattr__(self, "parents", parents_tuple)

        if kind in _TARGETED_KINDS:
            _require_non_empty_str(self.target, "target")
        elif self.target is not None:
            raise ValueError(f"{kind.value} thoughts must not set a target")

        if isinstance(self.tick, bool) or not isinstance(self.tick, int):
            raise ValueError(f"tick must be an int >= 0, got {self.tick!r}")
        if self.tick < 0:
            raise ValueError(f"tick must be >= 0, got {self.tick!r}")

        if not isinstance(self.note, str):
            raise ValueError(f"note must be a string, got {self.note!r}")


def make_thought(
    author: str,
    kind: ThoughtKind,
    claim: str,
    confidence: float,
    parents: tuple[str, ...] = (),
    target: str | None = None,
    tick: int = 0,
    note: str = "",
    id: str | None = None,
) -> Thought:
    """Create a :class:`Thought`, generating an id when none is supplied.

    Generated ids combine the author, a process-local counter and a short
    random suffix, e.g. ``alice-3-9f2ac41b07e1``. Callers must not depend on
    the exact format.
    """
    if id is None:
        id = f"{author}-{next(_counter)}-{uuid.uuid4().hex[:12]}"
    return Thought(
        id=id,
        author=author,
        kind=kind,
        claim=claim,
        confidence=confidence,
        parents=tuple(parents),
        target=target,
        tick=tick,
        note=note,
    )
