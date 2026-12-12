"""Command line interface: ``python3 -m thought.cli demo|bench``.

``demo`` prints one trial trace (thoughts published, challenged and
retracted, plus the consensus). It defaults to the poisoned scenario so
the challenge/retraction path is visible. ``bench`` runs all three modes
in both scenarios and prints a table followed by the same results as
JSON. Exit codes: 0 ok, 2 usage error, 1 runtime error.
"""

from __future__ import annotations

import argparse
import json
import sys

from .sim import MODES, SCENARIOS, claim_for, run_simulation, run_trial


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m thought.cli",
        description="Thought Protocol simulation demo and benchmark.",
    )
    subparsers = parser.add_subparsers(dest="command")

    demo = subparsers.add_parser("demo", help="print one trial trace")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--scenario", choices=SCENARIOS, default="poisoned")
    demo.add_argument("--mode", choices=MODES, default="thought")
    demo.add_argument("--agents", type=int, default=5)
    demo.add_argument("--candidates", type=int, default=6)

    bench = subparsers.add_parser(
        "bench", help="run 3 modes x 2 scenarios and print a table + JSON"
    )
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--trials", type=int, default=300)
    bench.add_argument("--agents", type=int, default=5)
    bench.add_argument("--candidates", type=int, default=6)
    return parser


def format_table(results: list[dict]) -> str:
    """Render run_simulation dicts as a plain-text table."""
    header = (
        f"{'mode':<10} {'scenario':<10} {'trials':>6} {'accuracy':>9} "
        f"{'rounds':>7} {'messages':>9} {'consensus':>10}"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        lines.append(
            f"{result['mode']:<10} {result['scenario']:<10} "
            f"{result['trials']:>6} {result['accuracy']:>9.3f} "
            f"{result['mean_rounds']:>7.2f} {result['mean_messages']:>9.1f} "
            f"{result['consensus_rate']:>10.3f}"
        )
    return "\n".join(lines)


def _demo(args: argparse.Namespace) -> int:
    outcome = run_trial(
        seed=args.seed,
        n_agents=args.agents,
        n_candidates=args.candidates,
        mode=args.mode,
        scenario=args.scenario,
    )
    print(
        f"demo: mode={args.mode} scenario={args.scenario} seed={args.seed} "
        f"agents={args.agents} candidates={args.candidates}"
    )
    for line in outcome.trace:
        print(f"  {line}")
    print(f"true culprit: {claim_for(outcome.culprit)}")
    if outcome.answer is not None:
        verdict = "correct" if outcome.answer == outcome.culprit else "WRONG"
        print(f"group answer {claim_for(outcome.answer)}: {verdict}")
    print(
        f"rounds={outcome.rounds} messages={outcome.messages} "
        f"accuracy contribution={outcome.accuracy:.2f}"
    )
    return 0


def _bench(args: argparse.Namespace) -> int:
    results = [
        run_simulation(
            seed=args.seed,
            trials=args.trials,
            n_agents=args.agents,
            n_candidates=args.candidates,
            mode=mode,
            scenario=scenario,
        )
        for scenario in SCENARIOS
        for mode in MODES
    ]
    print(format_table(results))
    print(json.dumps(results, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns 0 ok, 2 usage error, 1 runtime error."""
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse usage error (or --help)
        return int(exc.code or 0)
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2
    try:
        if args.command == "demo":
            return _demo(args)
        return _bench(args)
    except Exception as exc:  # runtime error
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
