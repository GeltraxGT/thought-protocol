"""Tests for thought.confidence: log-odds pooling algebra."""

import math
import unittest

from thought.confidence import (
    challenge_discount,
    combine,
    endorse_boost,
    logit,
    sigmoid,
)


class TestLogitSigmoid(unittest.TestCase):
    def test_logit_of_half_is_zero(self):
        self.assertEqual(logit(0.5), 0.0)

    def test_sigmoid_of_zero_is_half(self):
        self.assertEqual(sigmoid(0.0), 0.5)

    def test_round_trip(self):
        for p in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
            with self.subTest(p=p):
                self.assertAlmostEqual(sigmoid(logit(p)), p, places=12)

    def test_logit_antisymmetry(self):
        for p in (0.1, 0.3, 0.7, 0.9):
            self.assertAlmostEqual(logit(p), -logit(1.0 - p), places=12)

    def test_logit_clamps_extremes(self):
        self.assertTrue(math.isfinite(logit(0.0)))
        self.assertTrue(math.isfinite(logit(1.0)))
        self.assertLess(logit(0.0), -20.0)
        self.assertGreater(logit(1.0), 20.0)
        self.assertEqual(logit(0.0), logit(1e-9))
        self.assertEqual(logit(1.0), logit(1.0 - 1e-9))

    def test_sigmoid_stable_for_large_magnitudes(self):
        self.assertEqual(sigmoid(1000.0), 1.0)
        self.assertEqual(sigmoid(-1000.0), 0.0)
        self.assertTrue(0.0 < sigmoid(-30.0) < 1.0)
        self.assertTrue(0.0 < sigmoid(30.0) < 1.0)

    def test_non_finite_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                logit(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sigmoid(bad)


class TestCombine(unittest.TestCase):
    def test_empty_contributions_return_prior(self):
        self.assertEqual(combine(0.3, []), 0.3)
        self.assertEqual(combine(0.5, iter(())), 0.5)

    def test_neutral_contribution_changes_nothing(self):
        self.assertAlmostEqual(combine(0.7, [(0.5, 1.0)]), 0.7, places=12)
        self.assertAlmostEqual(combine(0.7, [(0.5, 100.0)]), 0.7, places=12)

    def test_zero_weight_ignores_contribution(self):
        self.assertAlmostEqual(combine(0.7, [(0.99, 0.0)]), 0.7, places=12)

    def test_supporting_contribution_raises(self):
        self.assertGreater(combine(0.5, [(0.8, 1.0)]), 0.5)

    def test_opposing_contribution_lowers(self):
        self.assertLess(combine(0.5, [(0.2, 1.0)]), 0.5)

    def test_single_contribution_from_neutral_prior(self):
        self.assertAlmostEqual(combine(0.5, [(0.8, 1.0)]), 0.8, places=12)

    def test_pooling_is_monotonic_in_contribution_confidence(self):
        values = [combine(0.5, [(c, 1.0)]) for c in (0.1, 0.3, 0.5, 0.7, 0.9)]
        self.assertEqual(values, sorted(values))
        self.assertLess(values[0], values[-1])

    def test_pooling_is_monotonic_in_weight(self):
        values = [combine(0.5, [(0.8, w)]) for w in (0.0, 0.5, 1.0, 2.0, 4.0)]
        self.assertEqual(values, sorted(values))

    def test_agreeing_contributions_compound(self):
        one = combine(0.5, [(0.8, 1.0)])
        two = combine(0.5, [(0.8, 1.0), (0.8, 1.0)])
        self.assertGreater(two, one)
        self.assertLess(two, 1.0)

    def test_equal_opposites_cancel(self):
        self.assertAlmostEqual(
            combine(0.5, [(0.8, 1.0), (0.2, 1.0)]), 0.5, places=12
        )

    def test_matches_log_odds_formula(self):
        expected = sigmoid(logit(0.6) + 0.5 * logit(0.9) + 2.0 * logit(0.4))
        self.assertAlmostEqual(
            combine(0.6, [(0.9, 0.5), (0.4, 2.0)]), expected, places=12
        )

    def test_result_stays_inside_unit_interval(self):
        result = combine(0.99, [(0.999, 10.0)] * 50)
        self.assertLessEqual(result, 1.0)
        result = combine(0.01, [(0.001, 10.0)] * 50)
        self.assertGreaterEqual(result, 0.0)

    def test_negative_weight_rejected(self):
        with self.assertRaises(ValueError):
            combine(0.5, [(0.8, -0.1)])


class TestChallengeEndorse(unittest.TestCase):
    def test_zero_strength_is_noop(self):
        self.assertAlmostEqual(challenge_discount(0.7, 0.0), 0.7, places=12)
        self.assertAlmostEqual(endorse_boost(0.7, 0.0), 0.7, places=12)

    def test_challenge_lowers_endorse_raises(self):
        self.assertLess(challenge_discount(0.7, 1.0), 0.7)
        self.assertGreater(endorse_boost(0.7, 1.0), 0.7)

    def test_monotonic_in_strength(self):
        discounts = [challenge_discount(0.7, s) for s in (0.0, 0.5, 1.0, 2.0)]
        boosts = [endorse_boost(0.7, s) for s in (0.0, 0.5, 1.0, 2.0)]
        self.assertEqual(discounts, sorted(discounts, reverse=True))
        self.assertEqual(boosts, sorted(boosts))

    def test_challenge_and_endorse_are_inverses(self):
        for confidence in (0.2, 0.5, 0.8):
            for strength in (0.3, 1.0, 2.5):
                with self.subTest(confidence=confidence, strength=strength):
                    self.assertAlmostEqual(
                        endorse_boost(
                            challenge_discount(confidence, strength), strength
                        ),
                        confidence,
                        places=12,
                    )
                    self.assertAlmostEqual(
                        challenge_discount(
                            endorse_boost(confidence, strength), strength
                        ),
                        confidence,
                        places=12,
                    )

    def test_negative_strength_rejected(self):
        with self.assertRaises(ValueError):
            challenge_discount(0.7, -1.0)
        with self.assertRaises(ValueError):
            endorse_boost(0.7, -1.0)

    def test_extreme_strength_saturates_without_overflow(self):
        self.assertGreaterEqual(challenge_discount(0.7, 1000.0), 0.0)
        self.assertLessEqual(endorse_boost(0.7, 1000.0), 1.0)


if __name__ == "__main__":
    unittest.main()
