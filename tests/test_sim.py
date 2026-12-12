"""Tests for Slice B: agents, simulation, CLI.

These depend on the Slice A API exactly as specified in CONTRACT.md
(thought.protocol, thought.confidence, thought.graph).
"""

import contextlib
import io
import random
import unittest

from thought.agents import Agent, Clue, generate_trial
from thought.cli import main as cli_main
from thought.sim import MODES, SCENARIOS, run_simulation, run_trial


class TestAgents(unittest.TestCase):
    def test_decide_picks_best_supported_candidate(self):
        agent = Agent(
            name="agent-0",
            clues=(Clue(2, 0.8), Clue(2, 0.7), Clue(1, 0.6)),
        )
        candidate, confidence = agent.decide(6)
        self.assertEqual(candidate, 2)
        self.assertGreater(confidence, 0.8)

    def test_decide_no_clues_is_neutral(self):
        agent = Agent(name="agent-0", clues=())
        candidate, confidence = agent.decide(6)
        self.assertEqual(confidence, 0.5)

    def test_poisoned_agent_decides_fabricated(self):
        agent = Agent(
            name="agent-0",
            clues=(Clue(1, 0.85), Clue(1, 0.85)),
            fabricated_candidate=4,
        )
        candidate, confidence = agent.decide(6)
        self.assertEqual(candidate, 4)
        self.assertGreater(confidence, 0.9)
        self.assertTrue(agent.poisoned)

    def test_generate_trial_standard_has_no_poisoned_agent(self):
        trial = generate_trial(
            random.Random(42), n_agents=5, n_candidates=6, scenario="standard"
        )
        self.assertEqual(len(trial.agents), 5)
        self.assertFalse(any(a.poisoned for a in trial.agents))
        self.assertIn(trial.culprit, range(6))
        self.assertNotEqual(trial.decoy, trial.culprit)

    def test_generate_trial_poisoned_has_exactly_one(self):
        trial = generate_trial(
            random.Random(42), n_agents=5, n_candidates=6, scenario="poisoned"
        )
        poisoned = [a for a in trial.agents if a.poisoned]
        self.assertEqual(len(poisoned), 1)
        self.assertNotEqual(poisoned[0].fabricated_candidate, trial.culprit)

    def test_generate_trial_deterministic(self):
        first = generate_trial(
            random.Random(7), n_agents=5, n_candidates=6, scenario="poisoned"
        )
        second = generate_trial(
            random.Random(7), n_agents=5, n_candidates=6, scenario="poisoned"
        )
        self.assertEqual(first, second)

    def test_should_challenge_overconfident_contradiction(self):
        agent = Agent(name="agent-1", clues=(Clue(3, 0.8), Clue(3, 0.75)))
        self.assertTrue(
            agent.should_challenge(
                author="agent-0",
                claim_candidate=1,
                claim_confidence=0.95,
                n_candidates=6,
            )
        )
        # Agreeing claim, own thought, and modest claim are not challenged.
        self.assertFalse(
            agent.should_challenge(
                author="agent-0",
                claim_candidate=3,
                claim_confidence=0.95,
                n_candidates=6,
            )
        )
        self.assertFalse(
            agent.should_challenge(
                author="agent-1",
                claim_candidate=1,
                claim_confidence=0.95,
                n_candidates=6,
            )
        )
        self.assertFalse(
            agent.should_challenge(
                author="agent-0",
                claim_candidate=1,
                claim_confidence=0.6,
                n_candidates=6,
            )
        )


class TestRunSimulation(unittest.TestCase):
    def test_result_shape_and_ranges(self):
        for mode in MODES:
            for scenario in SCENARIOS:
                result = run_simulation(
                    seed=42, trials=30, mode=mode, scenario=scenario
                )
                self.assertEqual(
                    set(result),
                    {
                        "mode",
                        "scenario",
                        "trials",
                        "accuracy",
                        "mean_rounds",
                        "mean_messages",
                        "consensus_rate",
                    },
                )
                self.assertEqual(result["mode"], mode)
                self.assertEqual(result["scenario"], scenario)
                self.assertEqual(result["trials"], 30)
                self.assertGreaterEqual(result["accuracy"], 0.0)
                self.assertLessEqual(result["accuracy"], 1.0)
                self.assertGreaterEqual(result["consensus_rate"], 0.0)
                self.assertLessEqual(result["consensus_rate"], 1.0)

    def test_deterministic_per_seed(self):
        first = run_simulation(seed=42, trials=50, mode="thought", scenario="poisoned")
        second = run_simulation(seed=42, trials=50, mode="thought", scenario="poisoned")
        self.assertEqual(first, second)

    def test_different_seed_differs(self):
        first = run_simulation(seed=42, trials=100, mode="thought")
        second = run_simulation(seed=43, trials=100, mode="thought")
        self.assertNotEqual(first, second)

    def test_rounds_and_messages_by_mode(self):
        isolated = run_simulation(seed=42, trials=20, mode="isolated")
        self.assertEqual(isolated["mean_rounds"], 1.0)
        self.assertEqual(isolated["mean_messages"], 0.0)

        result = run_simulation(seed=42, trials=20, mode="result", n_agents=5)
        self.assertEqual(result["mean_rounds"], 2.0)
        self.assertEqual(result["mean_messages"], 5.0)

        thought = run_simulation(seed=42, trials=20, mode="thought")
        self.assertGreaterEqual(thought["mean_rounds"], 2.0)
        self.assertLessEqual(thought["mean_rounds"], 3.0)
        # Evidence + hypothesis per agent alone is 4 messages per agent.
        self.assertGreater(thought["mean_messages"], 20.0)

    def test_poisoned_thought_mode_retracts(self):
        # Retractions add a third round; with seed 42 they happen in
        # (nearly) every poisoned trial.
        result = run_simulation(
            seed=42, trials=50, mode="thought", scenario="poisoned"
        )
        self.assertGreater(result["mean_rounds"], 2.5)

    def test_sharing_beats_isolated_and_retraction_helps(self):
        # Fixed-seed empirical checks (seed 42, 300 trials). Thought mode
        # is not asserted to beat result mode in the standard scenario:
        # at this size they are statistically tied there. The retraction
        # path is where thought mode earns its extra messages.
        isolated = run_simulation(seed=42, trials=300, mode="isolated")
        result = run_simulation(seed=42, trials=300, mode="result")
        thought = run_simulation(seed=42, trials=300, mode="thought")
        self.assertGreater(result["accuracy"], isolated["accuracy"])
        self.assertGreater(thought["accuracy"], isolated["accuracy"])

        result_poisoned = run_simulation(
            seed=42, trials=300, mode="result", scenario="poisoned"
        )
        thought_poisoned = run_simulation(
            seed=42, trials=300, mode="thought", scenario="poisoned"
        )
        self.assertGreater(
            thought_poisoned["accuracy"], result_poisoned["accuracy"]
        )

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            run_simulation(mode="telepathy")
        with self.assertRaises(ValueError):
            run_simulation(scenario="cursed")
        with self.assertRaises(ValueError):
            run_simulation(trials=0)
        with self.assertRaises(ValueError):
            run_simulation(n_agents=0)
        with self.assertRaises(ValueError):
            run_simulation(n_candidates=1)

    def test_single_agent_and_two_candidates(self):
        for mode in MODES:
            result = run_simulation(
                seed=1, trials=10, n_agents=1, n_candidates=2, mode=mode,
                scenario="poisoned",
            )
            self.assertGreaterEqual(result["accuracy"], 0.0)
            self.assertLessEqual(result["accuracy"], 1.0)


class TestRunTrial(unittest.TestCase):
    def test_poisoned_demo_trial_shows_challenge_and_retraction(self):
        outcome = run_trial(seed=42, mode="thought", scenario="poisoned")
        trace = "\n".join(outcome.trace)
        self.assertIn("CHALLENGE", trace)
        self.assertIn("RETRACTION", trace)
        self.assertIn("consensus:", trace)
        self.assertEqual(outcome.rounds, 3)
        self.assertIsNotNone(outcome.answer)


class TestCli(unittest.TestCase):
    def _run_cli(self, argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli_main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_demo_ok(self):
        code, out, _ = self._run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("RETRACTION", out)
        self.assertIn("true culprit:", out)

    def test_bench_ok(self):
        code, out, _ = self._run_cli(["bench", "--trials", "20"])
        self.assertEqual(code, 0)
        for mode in MODES:
            self.assertIn(mode, out)
        self.assertIn('"accuracy"', out)

    def test_usage_errors_exit_2(self):
        self.assertEqual(self._run_cli([])[0], 2)
        self.assertEqual(self._run_cli(["bogus"])[0], 2)
        self.assertEqual(self._run_cli(["demo", "--scenario", "cursed"])[0], 2)

    def test_runtime_error_exit_1(self):
        code, _, err = self._run_cli(["bench", "--trials", "0"])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
