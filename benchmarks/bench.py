"""Benchmark: 3 modes x 2 scenarios, seed 42, 300 trials each.

Run from the repository root:

    python3 benchmarks/bench.py

Writes ``benchmarks/results.json`` and prints a table. Deterministic:
the same seed always produces the same numbers. Metric definitions are
in ``thought/sim.py``'s module docstring.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from thought.cli import format_table  # noqa: E402
from thought.sim import MODES, SCENARIOS, run_simulation  # noqa: E402

SEED = 42
TRIALS = 300


def main() -> int:
    results = [
        run_simulation(seed=SEED, trials=TRIALS, mode=mode, scenario=scenario)
        for scenario in SCENARIOS
        for mode in MODES
    ]
    output = {"seed": SEED, "trials": TRIALS, "results": results}
    results_path = Path(__file__).resolve().parent / "results.json"
    results_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(format_table(results))
    print(f"wrote {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
