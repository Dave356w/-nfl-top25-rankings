"""tools/build_participation.py: who took the field, and recovered stat rows."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_participation import _name, build  # noqa: E402

KICKOFF = "2026-09-13T17:00:00+00:00"           # week 1 Sunday


def frames():
    games = {"nfl.g.1": {"kickoff_utc": KICKOFF, "players": {
        "yahoo:1": {"pos": "WR", "team": "KC", "name": "Alpha One"},       # by ID, played, stat row
        "yahoo:2": {"pos": "RB", "team": "KC", "name": "Bravo Two Jr."},   # by name, snaps, no stat
        "yahoo:3": {"pos": "TE", "team": "LAC", "name": "Charlie Three"},  # by name, inactive
        "yahoo:4": {"pos": "WR", "team": "LAC", "name": "Nobody Here"},    # unmatched: left out
        "yahoo:5": {"pos": "DEF", "team": "LAC", "name": "Chargers"},      # team defense: left out
    }}}
    snaps = pd.DataFrame([
        {"game_id": "2026_01_KC_LAC", "week": "1", "team": "KC", "opponent": "LAC",
         "pfr_player_id": "A1", "offense_snaps": "50", "st_snaps": "0"},
        {"game_id": "2026_01_KC_LAC", "week": "1", "team": "KC", "opponent": "LAC",
         "pfr_player_id": "B2", "offense_snaps": "0", "st_snaps": "9"},
    ])
    rosters = pd.DataFrame([
        {"full_name": "Alpha One", "week": "1", "team": "KC", "status": "ACT", "pfr_id": "A1", "gsis_id": "00-1"},
        {"full_name": "Bravo Two", "week": "1", "team": "KC", "status": "ACT", "pfr_id": "B2", "gsis_id": "00-2"},
        {"full_name": "Charlie Three", "week": "1", "team": "LAC", "status": "INA", "pfr_id": "C3", "gsis_id": "00-3"},
    ])
    ids = pd.DataFrame([{"yahoo_id": "1.0", "gsis_id": "00-1"}])
    stats = pd.DataFrame([{"game_id": "2026_01_KC_LAC", "player_id": "00-1",
                           "receptions": 4, "receiving_yards": 52, "receiving_tds": 1}])
    return games, snaps, rosters, ids, stats


class BuildParticipationTests(unittest.TestCase):
    def test_classifies_each_player_and_scores_recovered_rows(self):
        frame, audit = build(*frames())
        rows = frame.set_index("player_key")
        self.assertEqual(list(rows.index), ["yahoo:1", "yahoo:2", "yahoo:3"])
        self.assertEqual(rows.loc["yahoo:1", "stat_fp"], 13.2)          # 4*.5 + 5.2 + 6
        self.assertEqual(rows.loc["yahoo:1", "offense_snaps"], 50)
        self.assertEqual(rows.loc["yahoo:2", "snaps"], 9)               # special teams counts as played
        self.assertEqual(rows.loc["yahoo:2", "stat_fp"], "")
        self.assertEqual(rows.loc["yahoo:3", "snaps"], 0)
        self.assertEqual(rows.loc["yahoo:3", "roster_status"], "INA")
        self.assertEqual(rows.loc["yahoo:1", "nflverse_game_id"], "2026_01_KC_LAC")
        self.assertEqual((audit["matched_by_id"], audit["matched_by_name"], audit["unmatched"],
                          audit["defenses"]), (1, 2, 1, 1))

    def test_a_game_without_snap_counts_is_left_out(self):
        games, snaps, rosters, ids, stats = frames()
        games["nfl.g.1"]["kickoff_utc"] = "2026-09-20T17:00:00+00:00"   # week 2: no counts yet
        frame, audit = build(games, snaps, rosters, ids, stats)
        self.assertTrue(frame.empty)
        self.assertEqual(audit["games_without_snap_counts"], ["nfl.g.1"])

    def test_names_ignore_case_punctuation_and_suffixes(self):
        self.assertEqual(_name("Bravo Two Jr."), _name("bravo two"))
        self.assertEqual(_name("Amon-Ra St. Brown"), "amon ra st brown")


if __name__ == "__main__":
    unittest.main()
