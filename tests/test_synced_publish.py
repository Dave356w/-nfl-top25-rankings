"""Guards for the shared rankings/lineup projection snapshot."""

from __future__ import annotations

import sys
import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lineup_optimizer as lo
import run_synced
import run_showdown
from pipeline import market
from pipeline import notebook as nb
from pipeline import showdown
from test_showdown import _StubbedFeeds
from test_lineup_optimizer import _context


class PreparedSlateAdapterTests(unittest.TestCase):
    def test_final_rankings_mean_is_preserved_for_the_lineup(self):
        players = pd.DataFrame([
            {
                "Name": "Tee Higgins",
                "Position": "WR",
                "Team": "CIN",
                "Opponent": "TB",
                "Game Time": "2026-09-13T17:00:00Z",
                "Home Team": "CIN",
                "Away Team": "TB",
                "Salary": 33,
                "FPPG": 12.14,
                "Projected_FP": 13.03,
                "Projection_Source": "Sleeper half-PPR projection (2026 week 2)",
                "Depth_Rank": 2,
            }
        ])

        adapted = lo.yahoo_from_prepared_slate(players)

        self.assertEqual(float(adapted.iloc[0]["Projected_FP"]), 13.03)
        self.assertEqual(adapted.iloc[0]["Feed_Name"], "Tee Higgins")
        self.assertEqual(adapted.iloc[0]["Feed_Position"], "WR")
        self.assertEqual(adapted.iloc[0]["Key"], "tee higgins")
        self.assertEqual(float(adapted.iloc[0]["Fallback_Depth"]), 2.0)
        self.assertTrue(str(adapted.iloc[0]["Game_Time"].tz) == "UTC")


class ActiveWeekSlateTests(unittest.TestCase):
    @staticmethod
    def _two_week_feed():
        return pd.DataFrame([
            {
                "Game ID": "current-sun",
                "Game Time": "2026-09-20T17:00:00Z",
                "Team": "CHI",
                "Name": "Caleb Williams",
                "Position": "QB",
            },
            {
                "Game ID": "current-mon",
                "Game Time": "2026-09-22T00:15:00Z",
                "Team": "NYG",
                "Name": "Jaxson Dart",
                "Position": "QB",
            },
            {
                "Game ID": "next-sun",
                "Game Time": "2026-09-27T17:00:00Z",
                "Team": "CHI",
                "Name": "Caleb Williams",
                "Position": "QB",
            },
            {
                "Game ID": "next-mon",
                "Game Time": "2026-09-29T00:15:00Z",
                "Team": "NYG",
                "Name": "Jaxson Dart",
                "Position": "QB",
            },
        ])

    def test_monday_before_final_kickoff_keeps_the_ending_week(self):
        players = self._two_week_feed()
        caps = {
            "current-sun": 200,
            "current-mon": 200,
            "next-sun": 200,
            "next-mon": 200,
        }
        selected, selected_caps = nb.select_active_week_slate(
            players,
            caps,
            now=datetime(2026, 9, 21, 20, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(set(selected["Game ID"]), {"current-sun", "current-mon"})
        self.assertEqual(set(selected_caps), {"current-sun", "current-mon"})
        self.assertEqual(
            selected.loc[selected["Name"].eq("Caleb Williams"), "Game ID"].tolist(),
            ["current-sun"],
        )

    def test_selector_rolls_forward_after_final_game_grace(self):
        selected, selected_caps = nb.select_active_week_slate(
            self._two_week_feed(),
            {
                "current-sun": 200,
                "current-mon": 200,
                "next-sun": 200,
                "next-mon": 200,
            },
            now=datetime(2026, 9, 22, 7, 30, tzinfo=timezone.utc),
        )

        self.assertEqual(set(selected["Game ID"]), {"next-sun", "next-mon"})
        self.assertEqual(set(selected_caps), {"next-sun", "next-mon"})

    def test_same_player_cannot_be_assigned_to_two_games_in_selected_week(self):
        players = pd.DataFrame([
            {
                "Game ID": "game-a",
                "Game Time": "2026-09-20T17:00:00Z",
                "Team": "CHI",
                "Name": "Caleb Williams",
                "Position": "QB",
            },
            {
                "Game ID": "game-b",
                "Game Time": "2026-09-21T00:00:00Z",
                "Team": "CHI",
                "Name": "Caleb Williams",
                "Position": "QB",
            },
        ])
        with self.assertRaisesRegex(ValueError, "multiple games"):
            nb.select_active_week_slate(
                players,
                {},
                now=datetime(2026, 9, 20, 16, 0, tzinfo=timezone.utc),
            )

    @staticmethod
    def _thanksgiving_eve_feed():
        # 2026 week 11 ends with MNF Mon Nov 23; week 12 opens with GB @ LAR on
        # Wed Nov 25 (5pm PT), then Thanksgiving Thu Nov 26 through Mon Nov 30.
        def game(game_id, kickoff, team, name):
            return {"Game ID": game_id, "Game Time": kickoff, "Team": team,
                    "Name": name, "Position": "QB"}
        return pd.DataFrame([
            game("wk11-sun", "2026-11-22T18:00:00Z", "CHI", "Caleb Williams"),
            game("wk11-mon", "2026-11-24T01:15:00Z", "WAS", "Jayden Daniels"),
            game("wk12-wed", "2026-11-26T01:00:00Z", "GB", "Jordan Love"),
            game("wk12-thu", "2026-11-26T18:00:00Z", "DET", "Jared Goff"),
            game("wk12-sun", "2026-11-29T18:00:00Z", "BUF", "Josh Allen"),
            game("wk12-mon", "2026-12-01T01:15:00Z", "NYG", "Jaxson Dart"),
        ])

    def test_wednesday_game_opens_the_next_week_not_the_ending_one(self):
        # Monday afternoon, before MNF: week 11 only, without the Wednesday game.
        selected, _ = nb.select_active_week_slate(
            self._thanksgiving_eve_feed(), {},
            now=datetime(2026, 11, 23, 19, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(set(selected["Game ID"]), {"wk11-sun", "wk11-mon"})

    def test_wednesday_game_shares_a_slate_with_thanksgiving_through_monday(self):
        # Tuesday, after MNF grace: the whole of week 12, Wednesday included.
        selected, _ = nb.select_active_week_slate(
            self._thanksgiving_eve_feed(), {},
            now=datetime(2026, 11, 24, 17, 40, tzinfo=timezone.utc),
        )
        self.assertEqual(
            set(selected["Game ID"]),
            {"wk12-wed", "wk12-thu", "wk12-sun", "wk12-mon"},
        )

    def test_normalization_filters_next_week_before_repairing_misfiled_rows(self):
        def row(name, position, team, salary, game_id, kickoff, home, away):
            return {
                "name": name,
                "position": position,
                "team": team,
                "salary": salary,
                "fppg": 10,
                "gameCode": game_id,
                "gameStartTime": kickoff,
                "homeTeam": home,
                "awayTeam": away,
            }

        payload = {
            "players": {"result": [
                row("Caleb Williams", "QB", "CHI", 40, "current-chi",
                    "2026-09-20T17:00:00Z", "CHI", "MIN"),
                # Same-week Yahoo filing error: team CHI is attached to NE-PIT.
                row("Misfiled Bear", "WR", "CHI", 12, "current-other",
                    "2026-09-20T17:00:00Z", "NE", "PIT"),
                row("Patriot Receiver", "WR", "NE", 15, "current-other",
                    "2026-09-20T17:00:00Z", "NE", "PIT"),
                # Next week's CHI game is the ambiguity that previously made the
                # current-week repair unable to identify CHI's one real game.
                row("Caleb Williams", "QB", "CHI", 41, "next-chi",
                    "2026-09-27T17:00:00Z", "GB", "CHI"),
            ]},
            "salaryCapInfo": {"result": [{
                "singleGameSalaryCapMap": {
                    "current-chi": 200,
                    "current-other": 200,
                    "next-chi": 200,
                }
            }]},
        }
        selector = nb.select_active_week_slate

        def fixed_selector(players, caps, now=None, validate_assignments=True):
            return selector(
                players,
                caps,
                now=datetime(2026, 9, 20, 16, 0, tzinfo=timezone.utc),
                validate_assignments=validate_assignments,
            )

        with patch.object(nb, "select_active_week_slate", side_effect=fixed_selector):
            normalized, caps = nb.normalize_yahoo_data(payload)

        repaired = normalized.loc[normalized["Name"].eq("Misfiled Bear")].iloc[0]
        self.assertEqual(repaired["Game ID"], "current-chi")
        self.assertEqual(repaired["Opponent"], "MIN")
        self.assertNotIn("next-chi", set(normalized["Game ID"]))
        self.assertEqual(set(caps), {"current-chi", "current-other"})


class ConsistencyGateTests(unittest.TestCase):
    def setUp(self):
        self.rankings = {
            "snapshot_id": "snap-1",
            "rankings": {
                "QB": [{"player": "Dak Prescott", "fp": 18.8}],
                "WR": [{"player": "Tee Higgins", "fp": 13.03}],
            },
        }
        self.lineup = {
            "snapshot_id": "snap-1",
            "starters": [
                {"player": "Dak Prescott", "pos": "QB", "mean": 18.8},
                {"player": "Tee Higgins", "pos": "WR", "mean": 13.03},
            ],
            "bench": [],
        }
        self.pool = {
            "snapshot_id": "snap-1",
            "players": [
                {"player": "Dak Prescott", "pos": "QB", "mean": 18.8},
                {"player": "Tee Higgins", "pos": "WR", "mean": 13.03},
            ],
        }

    def test_matching_pages_pass(self):
        compared = run_synced.validate_page_consistency(
            self.rankings, self.lineup, self.pool
        )
        self.assertEqual(compared, 4)

    def test_a_projection_difference_blocks_publication(self):
        self.lineup["starters"][1]["mean"] = 12.38
        with self.assertRaisesRegex(ValueError, "tee higgins"):
            run_synced.validate_page_consistency(
                self.rankings, self.lineup, self.pool
            )

    def test_a_snapshot_difference_blocks_publication(self):
        self.lineup["snapshot_id"] = "older-snapshot"
        with self.assertRaisesRegex(ValueError, "snapshot_id"):
            run_synced.validate_page_consistency(
                self.rankings, self.lineup, self.pool
            )

    def showdown_game(self):
        return {
            "game_id": "nfl.g.1", "snapshot_id": "snap-1",
            "players": [{"name": "Dak Prescott", "pos": "QB", "fp": 18.8049}],
        }

    def test_showdown_uses_the_same_projection_allowing_display_rounding(self):
        self.assertEqual(run_synced.validate_page_consistency(
            self.rankings, self.lineup, self.pool, [self.showdown_game()]
        ), 5)

    def test_stale_showdown_snapshot_blocks_publication(self):
        game = self.showdown_game()
        game["snapshot_id"] = "yesterday"
        with self.assertRaisesRegex(ValueError, "snapshot_id"):
            run_synced.validate_page_consistency(
                self.rankings, self.lineup, self.pool, [game]
            )

    def test_showdown_mismatch_outside_the_top_rankings_blocks_publication(self):
        self.pool["players"].append({"player": "Reserve Receiver", "pos": "WR", "mean": 3.0})
        game = self.showdown_game()
        game["players"].append({"name": "Reserve Receiver", "pos": "WR", "fp": 5.0})
        with self.assertRaisesRegex(ValueError, "reserve receiver"):
            run_synced.validate_page_consistency(
                self.rankings, self.lineup, self.pool, [game]
            )

    def test_showdown_index_cannot_reference_an_unpublished_game(self):
        index = {"snapshot_id": "snap-1", "games": [{"game_id": "missing"}]}
        with self.assertRaisesRegex(ValueError, "index"):
            run_synced.validate_page_consistency(
                self.rankings, self.lineup, self.pool, [self.showdown_game()], index
            )


class SharedShowdownTests(unittest.TestCase):
    def setUp(self):
        _StubbedFeeds().install(self)

    def test_prepared_slate_reuses_final_means_without_fetching_again(self):
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = nb.prepare_slate_pool(nb.CFG)
        player = prepared["players"].iloc[0]
        prepared["players"].loc[0, "Projected_FP"] = 12.3456
        generated = datetime(2026, 9, 9, 21, 0, tzinfo=timezone.utc)
        with patch.object(nb, "prepare_slate_pool", side_effect=AssertionError("duplicate fetch")):
            with contextlib.redirect_stdout(io.StringIO()):
                payloads, index = showdown.build_slate(
                    prepared_slate=prepared, generated_at=generated,
                    snapshot_id="shared-test", optimize=False,
                )
        published = next(p for p in payloads[0]["players"] if p["name"] == player["Name"])
        self.assertEqual(published["fp"], 12.3456)
        self.assertEqual(payloads[0]["snapshot_id"], "shared-test")
        self.assertEqual(index["snapshot_id"], "shared-test")
        self.assertEqual(payloads[0]["generated_utc"], "2026-09-09T21:00:00Z")
        self.assertEqual(index["generated_utc"], payloads[0]["generated_utc"])

    def test_empty_shared_slate_replaces_stale_models_in_the_requested_directory(self):
        # An empty cap map no longer empties the slate: those games publish a
        # model and the page collects the cap. A slate is empty when no game has
        # a priced pool at all.
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = nb.prepare_slate_pool(nb.CFG)
            prepared["players"] = prepared["players"].iloc[0:0]
            payloads, index = showdown.build_slate(prepared_slate=prepared, optimize=False)
        self.assertEqual(index["status"], "empty")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "nfl.g.old.json").write_text("{}")
            run_showdown.write_outputs(payloads, index, path)
            self.assertFalse((path / "nfl.g.old.json").exists())
            self.assertEqual(json.loads((path / "index.json").read_text())["games"], [])

    def test_publisher_prepares_once_and_writes_all_views_with_one_snapshot(self):
        configured = [{"Name": "Drake Maye", "Position": "QB"}]
        market_rows = pd.DataFrame({
            "Key": [lo.normalize_name("Drake Maye"), lo.normalize_name("Sam Darnold")],
            "Team": ["NE", "SEA"],
            "Market_FP": [19.5, 16.0],
            "Market_Quality": ["good", "good"],
            "Market_Kickoff": ["2026-09-13T17:00:00Z", "2026-09-20T17:00:00Z"],
        })
        prepare_slate = nb.prepare_slate_pool

        def prepare_in_ascending_projection_order(*args, **kwargs):
            prepared = prepare_slate(*args, **kwargs)
            prepared["players"] = (
                prepared["players"].sort_values("Projected_FP").reset_index(drop=True)
            )
            return prepared

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {run_synced.run_lineup.MARKET_ENV: "1"}),
            patch.object(market, "market_reference", return_value=(market_rows, [])) as fetch_market,
            patch.object(nb, "prepare_slate_pool", side_effect=prepare_in_ascending_projection_order) as prepare,
            patch.object(lo, "load_sleeper_context", return_value=_context()),
            patch.object(lo, "load_roster", return_value=configured),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = run_synced.main([
                "--site-dir", directory, "--showdown-no-optimize",
            ])
            fetch_market.assert_called_once()
            self.assertEqual(code, 0)
            self.assertEqual(prepare.call_count, 1)
            root = Path(directory) / "data"
            paths = [root / "latest.json", root / "lineup/latest.json",
                     root / "lineup/pool.json", root / "showdown/index.json",
                     root / "showdown/nfl.g.1.json"]
            documents = [json.loads(path.read_text()) for path in paths]
            self.assertEqual(len({doc["snapshot_id"] for doc in documents}), 1)
            self.assertEqual(len({doc["generated_utc"] for doc in documents}), 1)
            showdown_players = {row["name"]: row for row in documents[-1]["players"]}
            self.assertEqual(showdown_players["Drake Maye"]["market_mean"], 19.5)
            self.assertIsNone(showdown_players["Sam Darnold"]["market_mean"])
            self.assertEqual(
                [name for name, row in showdown_players.items() if row["market_mean"] is not None],
                ["Drake Maye"],
            )


class SpreadPricingBuildTests(unittest.TestCase):
    def test_the_schedule_includes_the_playoffs(self):
        with (
            patch.object(run_synced.ats_research, "load_schedule") as load,
            patch.object(run_synced.ats_research, "load_composite", side_effect=OSError),
            patch.object(run_synced.kalshi, "fetch_markets", return_value=[]),
            patch.object(run_synced.team_form, "load_games", side_effect=OSError("offline")),
            patch.object(run_synced.spread_pricing, "publish", return_value=({"games": []}, 0)),
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
        ):
            run_synced._publish_spread_pricing(
                {"generated_at": "2027-01-16T12:00:00Z", "snapshot_id": "snap"}, Path("unused"))
        self.assertTrue(load.call_args.kwargs["playoffs"])


if __name__ == "__main__":
    unittest.main()
