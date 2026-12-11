#!/usr/bin/env python3
"""Compare a refitted zero-rate calibration with the one in production.

Used by .github/workflows/zero_refit.yml before it opens a weekly PR. Fails
(exit 1) when the refit should not be proposed:

  * a position/depth rate moves more than --max-change in one refit,
  * the refit trains on fewer rows than the current file,
  * a rate leaves no positive conditional variance (the loader would refuse it).

Writes a Markdown table of every rate that changed to --summary.

    python tools/check_zero_refit.py --old old.json --new model/zero_score_calibration.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import notebook as nb  # noqa: E402
from pipeline import zero_calibration  # noqa: E402

MAX_CHANGE = 0.15


def compare(old, new, max_change=MAX_CHANGE):
    """Return (problems, rows) where rows are (position, depth, old, new) for changed rates."""
    problems, rows = [], []
    if new.get("training_rows", 0) < old.get("training_rows", 0):
        problems.append(f"training rows fell from {old['training_rows']} to {new['training_rows']}")
    for pos in nb.VALID_POSITIONS:
        for depth in map(str, range(1, 5)):
            before, after = float(old["zero"][pos][depth]), float(new["zero"][pos][depth])
            if abs(after - before) > 1e-9:
                rows.append((pos, depth, before, after))
            if abs(after - before) > max_change:
                problems.append(f"{pos}{depth} moved {before:.3f} -> {after:.3f} (limit {max_change:.2f})")
            if not nb.zero_rate_is_representable(new["cv"][pos][depth], after):
                problems.append(f"{pos}{depth} rate {after:.3f} leaves no positive spread")
    return problems, rows


def summary(old, new, rows):
    lines = [f"Refit through {new['last_training_kickoff']}: {new['training_rows']:,} player-games in "
             f"{len(new['training_games'])} games (was {old['training_rows']:,} in {len(old['training_games'])}).",
             "", "| Position | Depth | Current | Refit | Change |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {p} | {'4+' if d == '4' else d} | {a:.1%} | {b:.1%} | {100 * (b - a):+.1f} pts |"
              for p, d, a, b in rows]
    if not rows:
        lines.append("| — | — | — | — | no change |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", default=str(ROOT / "model/zero_score_calibration.json"))
    parser.add_argument("--max-change", type=float, default=MAX_CHANGE)
    parser.add_argument("--summary")
    args = parser.parse_args(argv)
    old = json.loads(Path(args.old).read_text())
    new = json.loads(Path(args.new).read_text())
    zero_calibration.load(args.new, nb.LEGACY_CALIBRATED_CV, nb.LEGACY_ZERO_RATE)   # the loader's own checks
    problems, rows = compare(old, new, args.max_change)
    text = summary(old, new, rows)
    if args.summary:
        Path(args.summary).write_text(text)
    print(text)
    for problem in problems:
        print("::error::" + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
