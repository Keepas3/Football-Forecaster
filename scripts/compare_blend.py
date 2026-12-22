"""Compares the model, the bookmaker's odds and the locked mix of the two on the
matches locked with odds that have since been played.

Usage:
    uv run python scripts/compare_blend.py

Reads data/soccer.db, so pull first to have the latest locks and results. Small
samples swing a lot: judge on the probability score over a few hundred matches.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_predictor.prediction.tracking import compare_blend  # noqa: E402
from soccer_predictor.storage.db import init_db, session_scope  # noqa: E402

LABELS = {"model": "This model", "odds": "Bookmaker odds", "locked": "Locked (the mix)"}


def main() -> None:
    init_db()
    with session_scope() as session:
        results = compare_blend(session)

    graded, pending = results["locked"].graded_total, results["locked"].pending
    print(f"Matches locked with odds: {graded} played, {pending} still to play")
    if not graded:
        return
    print(f"{'':18}{'right result':>14}{'probability score (lower is better)':>40}")
    for name, label in LABELS.items():
        result = results[name]
        print(f"{label:18}{result.hit_rate:>14.1%}{result.mean_rps:>40.4f}")


if __name__ == "__main__":
    main()
