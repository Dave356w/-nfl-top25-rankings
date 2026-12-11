"""Weekly zero-rate refit: the builder's as-entered input and the PR guard."""
import csv
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import notebook as nb  # noqa: E402
from tools import build_zero_score_calibration as builder  # noqa: E402
from tools.check_zero_refit import compare, summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ZeroRefitTests(unittest.TestCase):
    def test_production_file_is_the_as_entered_fit_and_loads(self):
        artifact = nb.ZERO_CALIBRATION
        self.assertEqual(artifact["population"], "as_entered")
        self.assertIn("as entered", artifact["source"])
        self.assertEqual(artifact["family"], "eligible_pool_zero_only_v1")
        # Deep reserves score zero far more often than starters.
        self.assertGreater(nb.ZERO_RATE["RB"][3], 0.4)
        self.assertLess(nb.ZERO_RATE["RB"][1], 0.05)

    def test_builder_reads_the_exported_outcomes_and_respects_the_cutoff(self):
        rows = [
            {"game_id": f"g{i}", "kickoff_utc": "2026-10-01T17:00:00.000Z", "player": f"p{i}",
             "position": "RB", "depth": 3, "projected_fp": 4, "actual_yahoo_fp": 0 if i < 30 else 6,
             "outcome_kind": "stat_row", "cohort": "earlier"} for i in range(60)
        ] + [{"game_id": "late", "kickoff_utc": "2026-10-09T17:00:00.000Z", "player": "x", "position": "RB",
              "depth": 3, "projected_fp": 4, "actual_yahoo_fp": 0, "outcome_kind": "did_not_play",
              "cohort": "earlier"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            artifact = builder.build(path, "2026-10-09T12:00:00+00:00", "as_entered")
        self.assertEqual(artifact["training_rows"], 60)               # the late game is after the cutoff
        self.assertEqual(artifact["population"], "as_entered")
        # RB3 is shrunk toward its legacy prior (strength 20), then pooled with the
        # empty RB4 cell (legacy prior, weight 20) so rates never fall with depth.
        rb3 = (30 + 20 * nb.LEGACY_ZERO_RATE["RB"][3]) / (60 + 20)
        pooled = (rb3 * 80 + nb.LEGACY_ZERO_RATE["RB"][4] * 20) / 100
        self.assertAlmostEqual(float(artifact["zero"]["RB"]["3"]), pooled, places=9)
        self.assertEqual(artifact["zero"]["RB"]["3"], artifact["zero"]["RB"]["4"])
        for depth in "1234":                                           # positive shape is preserved
            old = nb.conditional_lognormal_cv(nb.LEGACY_CALIBRATED_CV["RB"][int(depth)],
                                              nb.LEGACY_ZERO_RATE["RB"][int(depth)])
            new = nb.conditional_lognormal_cv(artifact["cv"]["RB"][depth], artifact["zero"]["RB"][depth])
            self.assertAlmostEqual(float(old), float(new), places=12)

    def test_guard_blocks_large_moves_and_shrinking_data(self):
        old = json.loads((ROOT / "model/zero_score_calibration.json").read_text())
        self.assertEqual(compare(old, old), ([], []))
        new = deepcopy(old)
        new["zero"]["WR"]["4"] = float(old["zero"]["WR"]["4"]) + 0.05
        problems, rows = compare(old, new)
        self.assertEqual(problems, [])
        self.assertEqual([(p, d) for p, d, _, _ in rows], [("WR", "4")])
        self.assertIn("| WR | 4+ |", summary(old, new, rows))
        new["zero"]["TE"]["3"] = float(old["zero"]["TE"]["3"]) + 0.2
        new["training_rows"] = old["training_rows"] - 1
        problems, _ = compare(old, new)
        self.assertEqual(len(problems), 2)


if __name__ == "__main__":
    unittest.main()
