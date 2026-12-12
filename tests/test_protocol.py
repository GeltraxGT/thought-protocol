"""Tests for thought.protocol: the message model."""

import dataclasses
import unittest

from thought.protocol import Thought, ThoughtKind, make_thought


def hypothesis(**overrides):
    fields = dict(
        id="t1",
        author="alice",
        kind=ThoughtKind.HYPOTHESIS,
        claim="the culprit is Ada",
        confidence=0.7,
    )
    fields.update(overrides)
    return Thought(**fields)


class TestThoughtKind(unittest.TestCase):
    def test_kinds_are_strings(self):
        for kind in ThoughtKind:
            self.assertIsInstance(kind, str)

    def test_all_kinds_present(self):
        self.assertEqual(
            {k.name for k in ThoughtKind},
            {"HYPOTHESIS", "EVIDENCE", "ENDORSEMENT", "CHALLENGE", "RETRACTION"},
        )


class TestThoughtValidation(unittest.TestCase):
    def test_valid_thought_defaults(self):
        t = hypothesis()
        self.assertEqual(t.parents, ())
        self.assertIsNone(t.target)
        self.assertEqual(t.tick, 0)
        self.assertEqual(t.note, "")

    def test_frozen(self):
        t = hypothesis()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            t.confidence = 0.1

    def test_empty_id_rejected(self):
        for bad in ("", "   ", None, 42):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hypothesis(id=bad)

    def test_empty_author_rejected(self):
        for bad in ("", "  ", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hypothesis(author=bad)

    def test_empty_claim_rejected(self):
        for bad in ("", "   ", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hypothesis(claim=bad)

    def test_confidence_must_be_strictly_inside_unit_interval(self):
        for bad in (0.0, 1.0, -0.1, 1.1, float("nan"), float("inf"), "high", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hypothesis(confidence=bad)

    def test_confidence_near_bounds_accepted(self):
        self.assertEqual(hypothesis(confidence=0.001).confidence, 0.001)
        self.assertEqual(hypothesis(confidence=0.999).confidence, 0.999)

    def test_negative_tick_rejected(self):
        with self.assertRaises(ValueError):
            hypothesis(tick=-1)

    def test_non_int_tick_rejected(self):
        for bad in (1.5, "3", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hypothesis(tick=bad)

    def test_targeted_kinds_require_target(self):
        for kind in (
            ThoughtKind.ENDORSEMENT,
            ThoughtKind.CHALLENGE,
            ThoughtKind.RETRACTION,
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                hypothesis(kind=kind)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                hypothesis(kind=kind, target="  ")

    def test_targeted_kinds_accept_target(self):
        for kind in (
            ThoughtKind.ENDORSEMENT,
            ThoughtKind.CHALLENGE,
            ThoughtKind.RETRACTION,
        ):
            t = hypothesis(kind=kind, target="t0")
            self.assertEqual(t.target, "t0")

    def test_untargeted_kinds_reject_target(self):
        for kind in (ThoughtKind.HYPOTHESIS, ThoughtKind.EVIDENCE):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                hypothesis(kind=kind, target="t0")

    def test_kind_string_coerced(self):
        t = hypothesis(kind="evidence")
        self.assertIs(t.kind, ThoughtKind.EVIDENCE)

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            hypothesis(kind="rumour")
        with self.assertRaises(ValueError):
            hypothesis(kind=42)

    def test_parents_coerced_to_tuple(self):
        t = hypothesis(parents=["a", "b"])
        self.assertEqual(t.parents, ("a", "b"))

    def test_parents_must_be_ids(self):
        with self.assertRaises(ValueError):
            hypothesis(parents="t0")
        with self.assertRaises(ValueError):
            hypothesis(parents=("",))
        with self.assertRaises(ValueError):
            hypothesis(parents=(None,))


class TestMakeThought(unittest.TestCase):
    def test_generates_unique_ids(self):
        ids = {
            make_thought("alice", ThoughtKind.HYPOTHESIS, "c", 0.6).id
            for _ in range(100)
        }
        self.assertEqual(len(ids), 100)

    def test_explicit_id_kept(self):
        t = make_thought("alice", ThoughtKind.HYPOTHESIS, "c", 0.6, id="mine")
        self.assertEqual(t.id, "mine")

    def test_fields_pass_through(self):
        t = make_thought(
            "bob",
            ThoughtKind.CHALLENGE,
            "the culprit is Ada",
            0.8,
            parents=("t1",),
            target="t1",
            tick=3,
            note="alibi checks out",
        )
        self.assertEqual(t.author, "bob")
        self.assertIs(t.kind, ThoughtKind.CHALLENGE)
        self.assertEqual(t.parents, ("t1",))
        self.assertEqual(t.target, "t1")
        self.assertEqual(t.tick, 3)
        self.assertEqual(t.note, "alibi checks out")

    def test_validation_still_applies(self):
        with self.assertRaises(ValueError):
            make_thought("alice", ThoughtKind.ENDORSEMENT, "c", 0.6)


if __name__ == "__main__":
    unittest.main()
