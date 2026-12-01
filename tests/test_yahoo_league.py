"""Offline tests for the Yahoo league reader and the league page's analysis.

The fixtures copy the shape Yahoo's Fantasy API returns with ``format=json``:
resources are lists of one-key fragments and collections are ``{"0": ..., "count": n}``.
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lineup_optimizer as lo
import sleeper_fixtures as sf
from pipeline import league, yahoo_league as yl

KICKOFF = "2026-09-13T17:00:00Z"
BEFORE = "2026-09-13T12:00:00Z"


def yplayer(pid, name, team, position, selected=None, percent=None, ownership=None,
            team_full=None, status=None):
    meta = [{"player_key": f"461.p.{pid}"}, {"player_id": str(pid)},
            {"name": {"full": name, "first": name.split()[0]}},
            {"editorial_team_abbr": team}, {"editorial_team_full_name": team_full or team},
            {"display_position": position}, {"primary_position": position},
            {"eligible_positions": [{"position": position}]}, []]
    if status:
        meta.append({"status": status})
    extra = {}
    if selected:
        extra["selected_position"] = [{"coverage_type": "week", "week": "2"},
                                      {"position": selected}]
    if percent is not None:
        extra["percent_owned"] = [{"coverage_type": "week", "week": "2"}, {"value": percent}]
    if ownership:
        extra["ownership"] = {"ownership_type": ownership, "waiver_date": "2026-09-16"}
    return {"player": [meta, extra] if extra else [meta]}


def ycollection(items, name):
    out = {str(i): item for i, item in enumerate(items)}
    out["count"] = len(items)
    return out


def yteam(key, name, mine=False, points=None, projected=None):
    meta = [{"team_key": key}, {"team_id": key.split(".")[-1]}, {"name": name}, [],
            {"is_owned_by_current_login": 1} if mine else [],
            {"managers": [{"manager": {"nickname": "--hidden--"}}]}]
    extra = {}
    if points is not None:
        extra["team_points"] = {"coverage_type": "week", "week": "2", "total": str(points)}
        extra["team_projected_points"] = {"coverage_type": "week", "week": "2",
                                          "total": str(projected)}
        extra["win_probability"] = 0.6
    return {"team": [meta, extra] if extra else [meta]}


SETTINGS = {"league": [
    {"league_key": "461.l.777", "league_id": "777", "name": "Test League", "season": "2026",
     "current_week": 2, "num_teams": 2, "scoring_type": "head"},
    {"settings": [{
        "roster_positions": [
            {"roster_position": {"position": "QB", "count": 1}},
            {"roster_position": {"position": "WR", "count": 1}},
            {"roster_position": {"position": "RB", "count": 1}},
            {"roster_position": {"position": "W/R/T", "count": 1}},
            {"roster_position": {"position": "BN", "count": 3}},
            {"roster_position": {"position": "IR", "count": 1}},
        ],
        "stat_categories": {"stats": [{"stat": {"stat_id": 11, "name": "Receptions"}}]},
        "stat_modifiers": {"stats": [{"stat": {"stat_id": 11, "value": "1"}},
                                     {"stat": {"stat_id": 4, "value": "0.04"}}]},
    }]},
]}

LEAGUES = {"users": {"0": {"user": [{"guid": "x"}, {"games": {"0": {"game": [
    {"game_key": "461", "code": "nfl", "season": "2026"},
    {"leagues": {"0": {"league": [{"league_key": "461.l.777", "league_id": "777",
                                   "name": "Test League", "current_week": 2}]},
                 "count": 1}}]}, "count": 1}}]}, "count": 1}}

TEAMS = {"league": [{"league_key": "461.l.777"}, {"teams": ycollection(
    [yteam("461.l.777.t.1", "Mine", mine=True), yteam("461.l.777.t.2", "Rival")], "team")}]}

SCOREBOARD = {"league": [{"league_key": "461.l.777"}, {"scoreboard": {"0": {"matchups": {
    "0": {"matchup": {"week": "2", "status": "preevent", "is_playoffs": "0", "0": {"teams": {
        "0": yteam("461.l.777.t.1", "Mine", True, 0, 101.5),
        "1": yteam("461.l.777.t.2", "Rival", False, 0, 99.0), "count": 2}}}},
    "count": 1}}, "week": "2"}}]}

MY_ROSTER = [
    ("3", "Dak Prescott", "DAL", "QB", "QB"),
    ("1", "Jaylen Waddle", "MIA", "WR", "BN"),     # better than the set WR
    ("6", "Monday Guy", "BUF", "WR", "WR"),
    ("4", "Breece Hall", "NYJ", "RB", "RB"),
    ("2", "Tee Higgins", "CIN", "WR", "W/R/T"),    # ruled out
    ("10", "Bye Week Guy", "SEA", "RB", "BN"),
]
RIVAL_ROSTER = [
    ("5", "Harold Fannin Jr.", "CLE", "TE", "W/R/T"),
]
FREE_AGENTS = [
    ("11", "Waiver Back", "DAL", "RB", 3.0, "waivers"),
    ("12", "Deep Receiver", "MIA", "WR", 1.0, "freeagents"),
]


def roster_content(team_key, rows):
    players = [yplayer(pid, name, team, pos, selected) for pid, name, team, pos, selected in rows]
    return {"team": [[{"team_key": team_key}], {"roster": {
        "coverage_type": "week", "week": "2", "0": {"players": ycollection(players, "player")}}}]}


def free_agent_content():
    players = [yplayer(pid, name, team, pos, percent=pct, ownership=own)
               for pid, name, team, pos, pct, own in FREE_AGENTS]
    return {"league": [{"league_key": "461.l.777"}, {"players": ycollection(players, "player")}]}


def _sleeper():
    rows = [
        sf.player("1", "Jaylen Waddle", "MIA", "WR", "LWR", 1, yahoo_id=1),
        sf.player("2", "Tee Higgins", "CIN", "WR", "LWR", 1, injury="Out", yahoo_id=2),
        sf.player("3", "Dak Prescott", "DAL", "QB", "QB", 1, yahoo_id=3),
        sf.player("4", "Breece Hall", "NYJ", "RB", "RB", 1, yahoo_id=4),
        sf.player("5", "Harold Fannin", "CLE", "TE", "TE", 1, yahoo_id=5),
        sf.player("6", "Monday Guy", "BUF", "WR", "SWR", 2, yahoo_id=6),
        sf.player("10", "Bye Week Guy", "SEA", "RB", "RB", 1, yahoo_id=10),
        sf.player("11", "Waiver Back", "DAL", "RB", "RB", 1, yahoo_id=11),
        sf.player("12", "Deep Receiver", "MIA", "WR", "SWR", 3, yahoo_id=12),
    ]
    points = {"1": 13.2, "3": 19.4, "4": 14.1, "5": 7.3, "6": 6.0, "11": 12.5, "12": 2.0}
    raw = sf.projections(points)
    raw["1"]["rec"] = 6.0
    raw["5"]["rec"] = 4.0
    return sf.dump(rows), raw


def _yahoo_frame():
    rows = [("Jaylen Waddle", "WR", "MIA", "BUF"), ("Dak Prescott", "QB", "DAL", "PHI"),
            ("Breece Hall", "RB", "NYJ", "NE"), ("Harold Fannin Jr.", "TE", "CLE", "CIN"),
            ("Waiver Back", "RB", "DAL", "PHI"), ("Deep Receiver", "WR", "MIA", "BUF"),
            ("Monday Guy", "WR", "BUF", "MIA"), ("Tee Higgins", "WR", "CIN", "CLE")]
    frame = pd.DataFrame(rows, columns=["Feed_Name", "Feed_Position", "Team", "Opponent"])
    frame["Key"] = frame["Feed_Name"].map(lo.normalize_name)
    frame["Salary"] = 20
    frame["Projected_FP"] = 0.0
    frame["Fallback_Depth"] = 1.0
    frame["Game_Time"] = pd.to_datetime(KICKOFF)
    frame["Projection_Source"] = "fixture"
    return frame


def _context():
    reference = sf.reference(*_sleeper())
    context = {"season": 2026, "week": 2, "season_type": "regular",
               "players_fetched_utc": "2026-09-10T12:00:00+00:00"}
    return lo.sleeper_context(reference, context, _yahoo_frame())


def _raw_league():
    return {
        "league_key": "461.l.777", "week": 2, "calls": 7,
        "settings": yl.parse_settings(SETTINGS),
        "teams": yl.parse_teams(TEAMS),
        "matchups": yl.parse_scoreboard(SCOREBOARD),
        "rosters": {"461.l.777.t.1": yl.parse_roster(roster_content("461.l.777.t.1", MY_ROSTER)),
                    "461.l.777.t.2": yl.parse_roster(roster_content("461.l.777.t.2", RIVAL_ROSTER))},
        "free_agents": yl.parse_league_players(free_agent_content()),
        "points": {},
    }


class ParsingTests(unittest.TestCase):
    def test_settings_give_slots_and_reception_scoring(self):
        settings = yl.parse_settings(SETTINGS)
        self.assertEqual(settings["name"], "Test League")
        self.assertEqual(settings["current_week"], 2)
        self.assertEqual(settings["reception_points"], 1.0)
        self.assertEqual([p["position"] for p in settings["roster_positions"]],
                         ["QB", "WR", "RB", "W/R/T", "BN", "IR"])

    def test_a_league_that_does_not_score_receptions_reads_as_zero(self):
        raw = json.loads(json.dumps(SETTINGS))
        raw["league"][1]["settings"][0]["stat_categories"]["stats"] = [{"stat": {"stat_id": 4}}]
        raw["league"][1]["settings"][0]["stat_modifiers"]["stats"] = []
        self.assertEqual(yl.parse_settings(raw)["reception_points"], 0.0)

    def test_teams_mark_mine_and_drop_manager_details(self):
        teams = yl.parse_teams(TEAMS)
        self.assertEqual([t["name"] for t in teams], ["Mine", "Rival"])
        self.assertEqual([t["mine"] for t in teams], [True, False])
        self.assertNotIn("managers", json.dumps(teams))

    def test_scoreboard_pairs_teams_with_yahoo_numbers(self):
        (matchup,) = yl.parse_scoreboard(SCOREBOARD)
        self.assertEqual([t["team_key"] for t in matchup["teams"]],
                         ["461.l.777.t.1", "461.l.777.t.2"])
        self.assertEqual(matchup["teams"][0]["yahoo_projected"], 101.5)

    def test_roster_players_carry_their_selected_slot(self):
        players = yl.parse_roster(roster_content("461.l.777.t.1", MY_ROSTER))
        self.assertEqual(len(players), len(MY_ROSTER))
        self.assertEqual(players[1]["name"], "Jaylen Waddle")
        self.assertEqual(players[1]["selected"], "BN")
        self.assertEqual(players[4]["selected"], "W/R/T")

    def test_free_agents_carry_ownership(self):
        players = yl.parse_league_players(free_agent_content())
        self.assertEqual(players[0]["ownership_type"], "waivers")
        self.assertEqual(players[0]["percent_owned"], 3.0)

    def test_a_defense_takes_the_full_team_name(self):
        raw = {"league": [{}, {"players": ycollection(
            [yplayer(100013, "Denver", "Den", "DEF", team_full="Denver Broncos")], "player")}]}
        (player,) = yl.parse_league_players(raw)
        self.assertEqual(player["name"], "Denver Broncos")
        self.assertEqual(player["team"], "DEN")

    def test_an_empty_collection_parses_to_nothing(self):
        self.assertEqual(yl.parse_league_players({"league": [{}, {"players": []}]}), [])

    def test_league_discovery(self):
        leagues = yl.parse_leagues(LEAGUES)
        self.assertEqual(leagues[0]["league_key"], "461.l.777")
        self.assertEqual(leagues[0]["season"], 2026)

    def test_configuration_needs_all_three_secrets(self):
        self.assertFalse(yl.configured({"YAHOO_CLIENT_ID": "a", "YAHOO_CLIENT_SECRET": "b"}))
        self.assertTrue(yl.configured({"YAHOO_CLIENT_ID": "a", "YAHOO_CLIENT_SECRET": "b",
                                       "YAHOO_REFRESH_TOKEN": "c"}))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ClientTests(unittest.TestCase):
    def test_fetch_league_walks_every_resource(self):
        def opener(request, timeout=None):
            url = request.full_url
            if url.startswith(yl.TOKEN_URL):
                body = {"access_token": "t", "expires_in": 3600}
            elif "users;use_login=1" in url:
                body = {"fantasy_content": LEAGUES}
            elif url.split("?")[0].endswith("/settings"):
                body = {"fantasy_content": SETTINGS}
            elif url.split("?")[0].endswith("/teams"):
                body = {"fantasy_content": TEAMS}
            elif "scoreboard" in url:
                body = {"fantasy_content": SCOREBOARD}
            elif "/team/" in url and "t.1/roster" in url:
                body = {"fantasy_content": roster_content("461.l.777.t.1", MY_ROSTER)}
            elif "/team/" in url:
                body = {"fantasy_content": roster_content("461.l.777.t.2", RIVAL_ROSTER)}
            elif "status=A" in url:
                body = {"fantasy_content": free_agent_content() if "position=RB" in url
                        else {"league": [{}, {"players": []}]}}
            else:
                body = {"fantasy_content": {"league": [{}, {"players": []}]}}
            self.assertNotIn("format=json&format", url)
            return FakeResponse(json.dumps(body).encode())

        client = yl.Client("id", "secret", "refresh", opener=opener)
        raw = yl.fetch_league(client)
        self.assertEqual(raw["league_key"], "461.l.777")
        self.assertEqual(raw["week"], 2)
        self.assertEqual(len(raw["rosters"]), 2)
        self.assertEqual([p["name"] for p in raw["free_agents"]], ["Waiver Back", "Deep Receiver"])


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.payload = league.build(_raw_league(), _yahoo_frame(), _context(), now=BEFORE,
                                    generated_utc="2026-09-13T12:00:00Z")
        json.dumps(self.payload, allow_nan=False)

    def _mine(self):
        return next(t for t in self.payload["matchups"][0]["teams"] if t["mine"])

    def test_flex_slots_are_filled_after_fixed_ones(self):
        rules = league.slot_rules([{"position": "W/R/T", "count": 1}, {"position": "QB", "count": 1},
                                   {"position": "Q/W/R/T", "count": 1}, {"position": "W/R", "count": 1},
                                   {"position": "BN", "count": 5}, {"position": "DB", "count": 1}])
        self.assertEqual([slot for slot, _ in rules], ["QB", "W/R", "W/R/T", "Q/W/R/T"])

    def test_ppr_league_rescales_with_projected_receptions(self):
        best = {row["name"]: row for row in self._mine()["best_lineup"]}
        self.assertAlmostEqual(best["Jaylen Waddle"]["mean"], 13.2 + 0.5 * 6.0)
        self.assertAlmostEqual(best["Dak Prescott"]["mean"], 19.4)  # no receptions projected

    def test_set_lineup_counts_the_ruled_out_starter_at_zero(self):
        mine = self._mine()
        self.assertAlmostEqual(mine["set"]["mean"], 19.4 + 6.0 + 14.1 + 0.0)
        self.assertGreater(mine["best"]["mean"], mine["set"]["mean"])

    def test_win_probabilities_sum_to_one(self):
        a, b = self.payload["matchups"][0]["teams"]
        self.assertAlmostEqual(a["win_probability"] + b["win_probability"], 1.0)
        self.assertGreater(self._mine()["win_probability"], 0.5)

    def test_lineup_suggestions_start_the_benched_player(self):
        starts = [move["start"]["name"] for move in self.payload["suggestions"]["lineup"]]
        self.assertIn("Jaylen Waddle", starts)
        benched = [move["bench"]["name"] for move in self.payload["suggestions"]["lineup"]
                   if move["bench"]]
        self.assertIn("Tee Higgins", benched)

    def test_waiver_add_drops_the_least_useful_player(self):
        adds = self.payload["suggestions"]["adds"]
        self.assertEqual(adds[0]["add"]["name"], "Waiver Back")
        self.assertTrue(adds[0]["waivers"])
        self.assertIn(adds[0]["drop"]["name"], {"Tee Higgins", "Bye Week Guy", "Monday Guy"})
        self.assertGreater(adds[0]["gain"], 0)
        self.assertNotIn("Deep Receiver", [a["add"]["name"] for a in adds])

    def test_a_kicked_off_player_counts_his_points_and_stays_put(self):
        raw = _raw_league()
        raw["points"] = {"461.p.1": 20.0}
        payload = league.build(raw, _yahoo_frame(), _context(), now="2026-09-13T22:00:00Z")
        mine = next(t for t in payload["matchups"][0]["teams"] if t["mine"])
        bench = {row["name"]: row for row in mine["bench"]}
        self.assertEqual(bench["Jaylen Waddle"]["state"], "final")
        self.assertEqual(bench["Jaylen Waddle"]["mean"], 20.0)
        # Locked on the bench: neither the best lineup nor a suggestion may start him.
        self.assertNotIn("Jaylen Waddle", [row["name"] for row in mine["best_lineup"]])
        self.assertEqual(payload["suggestions"]["adds"], [])

    def test_win_probability_edges(self):
        self.assertEqual(league.win_probability({"mean": 10, "sd": 0}, {"mean": 9, "sd": 0}), 1.0)
        self.assertEqual(league.win_probability({"mean": 9, "sd": 0}, {"mean": 9, "sd": 0}), 0.5)


if __name__ == "__main__":
    unittest.main()


class SyncedHookTests(unittest.TestCase):
    def test_unconfigured_league_is_skipped_and_writes_nothing(self):
        import tempfile
        import unittest.mock
        import run_synced
        with unittest.mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(run_synced.build_league_payload({}, "2026-09-13T12:00:00Z"))
        with tempfile.TemporaryDirectory() as tmp:
            run_synced.write_league(None, Path(tmp) / "league")
            self.assertFalse((Path(tmp) / "league").exists())

    def test_a_yahoo_failure_publishes_an_error_not_an_exception(self):
        import unittest.mock
        import run_synced
        env = {"YAHOO_CLIENT_ID": "a", "YAHOO_CLIENT_SECRET": "b", "YAHOO_REFRESH_TOKEN": "c"}
        with unittest.mock.patch.dict("os.environ", env, clear=True), \
                unittest.mock.patch.object(yl, "fetch_league", side_effect=yl.YahooError("boom")), \
                unittest.mock.patch("sys.stderr", io.StringIO()):
            payload = run_synced.build_league_payload({}, "2026-09-13T12:00:00Z")
        self.assertEqual(payload["status"], "error")
        self.assertIn("boom", payload["error"])
