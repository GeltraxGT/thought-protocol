"""Tests for thought.graph: publication, retraction, consensus."""

import unittest

from thought.confidence import logit, sigmoid
from thought.graph import ThoughtGraph
from thought.protocol import ThoughtKind, make_thought


def publish(graph, author, kind, claim, confidence, **kwargs):
    return graph.publish(
        make_thought(author, kind, claim, confidence, **kwargs)
    )


class GraphTestCase(unittest.TestCase):
    def setUp(self):
        self.graph = ThoughtGraph()


class TestPublish(GraphTestCase):
    def test_publish_returns_thought_and_get_finds_it(self):
        t = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada did it", 0.7)
        self.assertIs(self.graph.get(t.id), t)

    def test_all_in_publish_order(self):
        a = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        b = publish(self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ben", 0.6)
        c = publish(
            self.graph, "alice", ThoughtKind.EVIDENCE, "Ada", 0.8, parents=(a.id,)
        )
        self.assertEqual(self.graph.all(), (a, b, c))

    def test_duplicate_id_rejected(self):
        t = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        with self.assertRaises(ValueError):
            publish(
                self.graph,
                "bob",
                ThoughtKind.HYPOTHESIS,
                "Ben",
                0.6,
                id=t.id,
            )

    def test_unknown_parent_rejected(self):
        with self.assertRaises(ValueError):
            publish(
                self.graph,
                "alice",
                ThoughtKind.EVIDENCE,
                "Ada",
                0.8,
                parents=("nope",),
            )

    def test_unknown_target_rejected(self):
        with self.assertRaises(ValueError):
            publish(
                self.graph,
                "alice",
                ThoughtKind.ENDORSEMENT,
                "Ada",
                0.8,
                target="nope",
            )

    def test_failed_publish_leaves_graph_unchanged(self):
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        with self.assertRaises(ValueError):
            publish(
                self.graph,
                "alice",
                ThoughtKind.EVIDENCE,
                "Ada",
                0.8,
                parents=("nope",),
            )
        self.assertEqual(len(self.graph.all()), 1)

    def test_get_unknown_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.graph.get("nope")

    def test_unknown_id_queries_raise_key_error(self):
        for query in (
            self.graph.children,
            self.graph.dependents,
            self.graph.is_retracted,
            self.graph.effective_confidence,
        ):
            with self.subTest(query=query), self.assertRaises(KeyError):
                query("nope")


class TestStructure(GraphTestCase):
    def setUp(self):
        super().setUp()
        self.root = publish(
            self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7
        )
        self.child = publish(
            self.graph,
            "bob",
            ThoughtKind.EVIDENCE,
            "Ada",
            0.8,
            parents=(self.root.id,),
        )
        self.grandchild = publish(
            self.graph,
            "carol",
            ThoughtKind.HYPOTHESIS,
            "Ada",
            0.9,
            parents=(self.child.id,),
        )
        self.unrelated = publish(
            self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ben", 0.6
        )

    def test_children_direct_only(self):
        self.assertEqual(self.graph.children(self.root.id), (self.child,))
        self.assertEqual(self.graph.children(self.grandchild.id), ())

    def test_dependents_transitive(self):
        self.assertEqual(
            self.graph.dependents(self.root.id),
            (self.child, self.grandchild),
        )
        self.assertEqual(
            self.graph.dependents(self.child.id), (self.grandchild,)
        )
        self.assertEqual(self.graph.dependents(self.unrelated.id), ())

    def test_dependents_diamond_counted_once(self):
        join = publish(
            self.graph,
            "alice",
            ThoughtKind.HYPOTHESIS,
            "Ada",
            0.85,
            parents=(self.child.id, self.grandchild.id),
        )
        dependents = self.graph.dependents(self.root.id)
        self.assertEqual(dependents, (self.child, self.grandchild, join))


class TestRetraction(GraphTestCase):
    def setUp(self):
        super().setUp()
        self.root = publish(
            self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7
        )
        self.child = publish(
            self.graph,
            "bob",
            ThoughtKind.EVIDENCE,
            "Ada",
            0.8,
            parents=(self.root.id,),
        )
        self.grandchild = publish(
            self.graph,
            "carol",
            ThoughtKind.HYPOTHESIS,
            "Ada",
            0.9,
            parents=(self.child.id,),
        )
        self.unrelated = publish(
            self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ben", 0.6
        )

    def retract_root(self):
        return publish(
            self.graph,
            "alice",
            ThoughtKind.RETRACTION,
            "Ada",
            0.9,
            target=self.root.id,
        )

    def test_retraction_marks_target(self):
        self.assertFalse(self.graph.is_retracted(self.root.id))
        self.retract_root()
        self.assertTrue(self.graph.is_retracted(self.root.id))
        self.assertFalse(self.graph.is_retracted(self.child.id))

    def test_retraction_makes_dependents_inactive(self):
        self.retract_root()
        active_ids = {t.id for t in self.graph.active()}
        self.assertNotIn(self.root.id, active_ids)
        self.assertNotIn(self.child.id, active_ids)
        self.assertNotIn(self.grandchild.id, active_ids)
        self.assertIn(self.unrelated.id, active_ids)

    def test_active_before_retraction_is_everything(self):
        self.assertEqual(self.graph.active(), self.graph.all())

    def test_retraction_by_non_author_rejected(self):
        with self.assertRaises(ValueError):
            publish(
                self.graph,
                "bob",
                ThoughtKind.RETRACTION,
                "Ada",
                0.9,
                target=self.root.id,
            )
        self.assertFalse(self.graph.is_retracted(self.root.id))

    def test_retracted_effective_confidence_is_zero(self):
        self.retract_root()
        self.assertEqual(self.graph.effective_confidence(self.root.id), 0.0)

    def test_retraction_is_monotonic(self):
        retraction = self.retract_root()
        publish(
            self.graph,
            "alice",
            ThoughtKind.RETRACTION,
            "Ada",
            0.9,
            target=retraction.id,
        )
        self.assertTrue(self.graph.is_retracted(retraction.id))
        self.assertTrue(self.graph.is_retracted(self.root.id))


class TestSubscribe(GraphTestCase):
    def test_subscriber_notified_of_others_thoughts(self):
        seen = []
        self.graph.subscribe("bob", seen.append)
        t = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        self.assertEqual(seen, [t])

    def test_author_not_notified_of_own_thoughts(self):
        seen = []
        self.graph.subscribe("alice", seen.append)
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        self.assertEqual(seen, [])
        t = publish(self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ben", 0.6)
        self.assertEqual(seen, [t])

    def test_unsubscribe_stops_notifications(self):
        seen = []
        unsubscribe = self.graph.subscribe("bob", seen.append)
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        unsubscribe()
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada again", 0.6)
        self.assertEqual(len(seen), 1)

    def test_unsubscribe_is_idempotent(self):
        unsubscribe = self.graph.subscribe("bob", lambda t: None)
        unsubscribe()
        unsubscribe()  # must not raise

    def test_multiple_subscribers_each_notified(self):
        seen_a, seen_b = [], []
        self.graph.subscribe("bob", seen_a.append)
        self.graph.subscribe("carol", seen_b.append)
        t = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        self.assertEqual(seen_a, [t])
        self.assertEqual(seen_b, [t])

    def test_same_author_can_subscribe_twice_independently(self):
        seen = []
        first = self.graph.subscribe("bob", seen.append)
        self.graph.subscribe("bob", seen.append)
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        self.assertEqual(len(seen), 2)
        first()
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada 2", 0.6)
        self.assertEqual(len(seen), 3)


class TestEffectiveConfidence(GraphTestCase):
    def setUp(self):
        super().setUp()
        self.target = publish(
            self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.7
        )

    def test_no_reactions_returns_base(self):
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), 0.7, places=12
        )

    def test_endorsement_boosts_by_its_log_odds(self):
        publish(
            self.graph,
            "bob",
            ThoughtKind.ENDORSEMENT,
            "Ada",
            0.8,
            target=self.target.id,
        )
        expected = sigmoid(logit(0.7) + logit(0.8))
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), expected, places=12
        )
        self.assertGreater(self.graph.effective_confidence(self.target.id), 0.7)

    def test_challenge_discounts_by_its_log_odds(self):
        publish(
            self.graph,
            "bob",
            ThoughtKind.CHALLENGE,
            "Ada",
            0.8,
            target=self.target.id,
        )
        expected = sigmoid(logit(0.7) - logit(0.8))
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), expected, places=12
        )
        self.assertLess(self.graph.effective_confidence(self.target.id), 0.7)

    def test_neutral_reactions_change_nothing(self):
        publish(
            self.graph,
            "bob",
            ThoughtKind.ENDORSEMENT,
            "Ada",
            0.5,
            target=self.target.id,
        )
        publish(
            self.graph,
            "carol",
            ThoughtKind.CHALLENGE,
            "Ada",
            0.5,
            target=self.target.id,
        )
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), 0.7, places=12
        )

    def test_equal_endorsement_and_challenge_cancel(self):
        publish(
            self.graph,
            "bob",
            ThoughtKind.ENDORSEMENT,
            "Ada",
            0.8,
            target=self.target.id,
        )
        publish(
            self.graph,
            "carol",
            ThoughtKind.CHALLENGE,
            "Ada",
            0.8,
            target=self.target.id,
        )
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), 0.7, places=12
        )

    def test_retracted_endorsement_no_longer_counts(self):
        endorsement = publish(
            self.graph,
            "bob",
            ThoughtKind.ENDORSEMENT,
            "Ada",
            0.8,
            target=self.target.id,
        )
        self.assertGreater(self.graph.effective_confidence(self.target.id), 0.7)
        publish(
            self.graph,
            "bob",
            ThoughtKind.RETRACTION,
            "Ada",
            0.9,
            target=endorsement.id,
        )
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), 0.7, places=12
        )

    def test_reactions_to_other_thoughts_do_not_count(self):
        other = publish(self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ben", 0.6)
        publish(
            self.graph,
            "carol",
            ThoughtKind.CHALLENGE,
            "Ben",
            0.9,
            target=other.id,
        )
        self.assertAlmostEqual(
            self.graph.effective_confidence(self.target.id), 0.7, places=12
        )


class TestConsensus(GraphTestCase):
    def test_no_thoughts_is_neutral(self):
        result = self.graph.consensus("Ada")
        self.assertEqual(
            result,
            {
                "claim": "Ada",
                "confidence": 0.5,
                "supporters": 0,
                "challengers": 0,
                "thoughts": 0,
            },
        )

    def test_single_thought_pools_from_neutral_prior(self):
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.8)
        result = self.graph.consensus("Ada")
        self.assertAlmostEqual(result["confidence"], 0.8, places=12)
        self.assertEqual(result["supporters"], 1)
        self.assertEqual(result["challengers"], 0)
        self.assertEqual(result["thoughts"], 1)

    def test_agreeing_thoughts_compound(self):
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.8)
        publish(self.graph, "bob", ThoughtKind.EVIDENCE, "Ada", 0.8)
        result = self.graph.consensus("Ada")
        self.assertAlmostEqual(
            result["confidence"],
            sigmoid(logit(0.8) + logit(0.8)),
            places=12,
        )
        self.assertEqual(result["supporters"], 2)
        self.assertEqual(result["thoughts"], 2)

    def test_other_claims_not_pooled(self):
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.8)
        publish(self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ben", 0.9)
        self.assertEqual(self.graph.consensus("Ada")["thoughts"], 1)
        self.assertEqual(self.graph.consensus("Ben")["thoughts"], 1)

    def test_challenge_lowers_consensus_and_counts(self):
        target = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.8)
        publish(
            self.graph,
            "bob",
            ThoughtKind.CHALLENGE,
            "Ada",
            0.75,
            target=target.id,
        )
        result = self.graph.consensus("Ada")
        self.assertEqual(result["challengers"], 1)
        expected_effective = sigmoid(logit(0.8) - logit(0.75))
        self.assertAlmostEqual(result["confidence"], expected_effective, places=12)

    def test_endorsement_raises_consensus(self):
        target = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.6)
        publish(
            self.graph,
            "bob",
            ThoughtKind.ENDORSEMENT,
            "Ada",
            0.8,
            target=target.id,
        )
        result = self.graph.consensus("Ada")
        self.assertAlmostEqual(
            result["confidence"], sigmoid(logit(0.6) + logit(0.8)), places=12
        )

    def test_supporters_counts_effective_at_least_half(self):
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.9)
        publish(self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ada", 0.4)
        result = self.graph.consensus("Ada")
        self.assertEqual(result["supporters"], 1)
        self.assertEqual(result["thoughts"], 2)

    def test_retracted_thoughts_excluded(self):
        target = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.8)
        publish(
            self.graph,
            "alice",
            ThoughtKind.RETRACTION,
            "Ada",
            0.9,
            target=target.id,
        )
        result = self.graph.consensus("Ada")
        self.assertEqual(result["confidence"], 0.5)
        self.assertEqual(result["thoughts"], 0)

    def test_dependents_of_retracted_excluded(self):
        root = publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ada", 0.8)
        publish(
            self.graph,
            "bob",
            ThoughtKind.EVIDENCE,
            "Ada",
            0.8,
            parents=(root.id,),
        )
        publish(
            self.graph,
            "alice",
            ThoughtKind.RETRACTION,
            "Ada",
            0.9,
            target=root.id,
        )
        self.assertEqual(self.graph.consensus("Ada")["thoughts"], 0)


class TestClaims(GraphTestCase):
    def test_claims_sorted_distinct_active_only(self):
        publish(self.graph, "alice", ThoughtKind.HYPOTHESIS, "Ben", 0.7)
        publish(self.graph, "bob", ThoughtKind.HYPOTHESIS, "Ada", 0.7)
        publish(self.graph, "carol", ThoughtKind.EVIDENCE, "Ada", 0.8)
        retracted = publish(
            self.graph, "alice", ThoughtKind.HYPOTHESIS, "Cid", 0.7
        )
        publish(
            self.graph,
            "alice",
            ThoughtKind.RETRACTION,
            "Cid",
            0.9,
            target=retracted.id,
        )
        self.assertEqual(self.graph.claims(), ["Ada", "Ben"])

    def test_claims_empty_graph(self):
        self.assertEqual(self.graph.claims(), [])


if __name__ == "__main__":
    unittest.main()
