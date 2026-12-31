import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import run_kalshi
from pipeline import ats_research, kalshi

NOW = datetime(2026, 12, 27, 14, 0, tzinfo=timezone.utc)


def page(hours, age_minutes=600):
    captured = None if age_minutes is None else (NOW - timedelta(minutes=age_minutes)).isoformat()
    return {"kalshi_captured_utc": captured, "snapshot_id": "daily",
            "games": [{"kickoff_utc": (NOW + timedelta(hours=h)).isoformat()} for h in hours]}


class DueTests(unittest.TestCase):
    def test_only_while_a_game_starts_soon(self):
        self.assertTrue(run_kalshi.due(page([4, 30]), NOW))
        self.assertFalse(run_kalshi.due(page([7]), NOW))
        self.assertFalse(run_kalshi.due(page([-1, 0]), NOW))       # started
        self.assertFalse(run_kalshi.due(page([]), NOW))            # off-season

    def test_recent_prices_are_left_alone_and_missing_ones_are_not(self):
        self.assertFalse(run_kalshi.due(page([4], age_minutes=5), NOW))
        self.assertTrue(run_kalshi.due(page([4], age_minutes=None), NOW))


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


if __name__ == "__main__":
    unittest.main()
