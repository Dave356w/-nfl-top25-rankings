import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import run_kalshi
from pipeline import ats_research, kalshi, spread_pricing

NOW = datetime(2026, 12, 27, 14, 0, tzinfo=timezone.utc)


def page(hours, age_minutes=600):
    captured = None if age_minutes is None else (NOW - timedelta(minutes=age_minutes)).isoformat()
    return {"kalshi_captured_utc": captured, "snapshot_id": "daily",
            "games": [{"kickoff_utc": (NOW + timedelta(hours=h)).isoformat()} for h in hours]}


class NextRefreshTests(unittest.TestCase):
    def minutes(self, hours, age_minutes=600):
        due = run_kalshi.next_refresh(page(hours, age_minutes), NOW)
        return None if due is None else round((due - NOW).total_seconds() / 60)

    def test_starts_six_hours_before_the_next_kickoff(self):
        self.assertEqual(self.minutes([4, 30]), 0)
        self.assertEqual(self.minutes([8]), 120)
        self.assertEqual(self.minutes([8], age_minutes=None), 120)
        self.assertEqual(self.minutes([4], age_minutes=None), 0)

    def test_stops_when_nothing_is_near(self):
        for hours in ([13], [-1, 0], []):           # later, started, off-season
            self.assertIsNone(self.minutes(hours))

    def test_every_half_hour_and_just_before_each_kickoff(self):
        self.assertEqual(self.minutes([4], age_minutes=5), 25)
        self.assertEqual(self.minutes([0.5, 4], age_minutes=1), 23)     # last call first
        self.assertEqual(self.minutes([0.25, 4], age_minutes=1), 29)    # prices are new enough
        self.assertIsNone(self.minutes([0.1], age_minutes=1))           # nothing left to lock


class RefreshTests(unittest.TestCase):
    def test_a_missing_feed_leaves_the_page_as_it_was(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.json"
            path.write_text(json.dumps(page([4])))
            before = path.read_bytes()
            for markets in (mock.Mock(side_effect=OSError("429")), mock.Mock(return_value=[])):
                with mock.patch.object(kalshi, "fetch_markets", markets), \
                        mock.patch.object(ats_research, "load_schedule"):
                    self.assertFalse(run_kalshi.refresh(Path(tmp), NOW))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["latest.json"])

    def test_the_schedule_includes_the_playoffs(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(kalshi, "fetch_markets", return_value=[{}]), \
                mock.patch.object(ats_research, "load_schedule") as load, \
                mock.patch.object(ats_research, "load_composite", side_effect=OSError), \
                mock.patch.object(spread_pricing, "publish", return_value=({"games": []}, 0)):
            (Path(tmp) / "latest.json").write_text(json.dumps(page([4])))
            self.assertTrue(run_kalshi.refresh(Path(tmp), NOW))
        self.assertTrue(load.call_args.kwargs["playoffs"])


if __name__ == "__main__":
    unittest.main()
