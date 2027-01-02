from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import ats_research, kalshi, spread_pricing as sp, team_form  # noqa: E402


def history(n=3000):
    """Finished games whose margins favour 3 and 7."""
    rng = np.random.default_rng(1)
    lines = rng.choice([-7.0, -3.0, -2.5, 2.5, 3.0, 6.5, 7.0], n)
    margins = np.round(lines + rng.normal(0, 13, n))
    margins[::8], margins[1::16] = 3 * np.sign(lines[::8]), 7 * np.sign(lines[1::16])
    return [dict(game_id=f"h{i}", season=2015 + i % 3, week=1, home_team="AAA", away_team="BBB",
                 gameday="2015-09-13", gametime="13:00", spread_line=l, home_score=40 + m, away_score=40.0,
                 home_spread_odds=-110.0, away_spread_odds=-110.0) for i, (l, m) in enumerate(zip(lines, margins))]


HISTORY = history()
MONDAY = "2026-12-15T01:15:00+00:00"


def schedule(monday_final=False):
    def row(gid, week, home, away, day, time, line, score=(None, None), odds=(-110.0, -110.0)):
        return dict(game_id=gid, season=2026, week=week, home_team=home, away_team=away, gameday=day,
                    gametime=time, spread_line=line, home_score=score[0], away_score=score[1],
                    home_spread_odds=odds[0], away_spread_odds=odds[1])
    return pd.DataFrame(HISTORY + [
        row("mon", 14, "JAX", "PIT", "2026-12-14", "20:15", 3.0, (27.0, 9.0) if monday_final else (None, None)),
        row("next", 15, "BUF", "KC", "2026-12-20", "13:00", -2.5, odds=(None, None)),
    ])


FIT = sp.fit_key_numbers([g["spread_line"] for g in HISTORY], [g["home_score"] - g["away_score"] for g in HISTORY])


class PricingTests(unittest.TestCase):
    def test_market_line_is_fair_at_its_own_prices(self):
        for line, home, away in ((3.0, -110, -110), (-7.5, -120, 100), (0.0, -105, -115)):
            g = sp.price_game(line, home, away, FIT)
            self.assertAlmostEqual(g["home_cover"] / (g["home_cover"] + g["away_cover"]),
                                   sp.fair_share(home, away), places=3)
            self.assertAlmostEqual(g["home_cover"] + g["push"] + g["away_cover"], 1, places=3)
            self.assertIsNone(g["pick"])
            self.assertLess(max(g["home_ev"], g["away_ev"]), 0)

    def test_half_points_across_three_are_worth_the_most(self):
        cover = {row[0]: row[1] for row in sp.price_game(3.0, -110, -110, FIT)["ladder"]}
        self.assertGreater(cover[2.5] - cover[3.5], 2 * (cover[4.5] - cover[5.5]))

    def test_push_only_on_whole_numbers(self):
        for line, _, push, _ in sp.price_game(3.0, -110, -110, FIT)["ladder"]:
            self.assertEqual(push > 0, float(line).is_integer())

    def test_an_earned_weight_moves_the_margin_and_can_make_a_pick(self):
        still = sp.price_game(3.0, -110, -110, FIT, 0.0, 14.0)
        moved = sp.price_game(3.0, -110, -110, FIT, 0.5, 14.0)
        self.assertEqual(still["margin"], still["market_margin"])
        self.assertGreater(moved["margin"], still["margin"])
        self.assertEqual((still["pick"], moved["pick"]), (None, "home"))

    def test_expected_value_refunds_pushes(self):
        self.assertAlmostEqual(sp.expected_value(0.5, 0.4, 100), 0.1)
        self.assertAlmostEqual(sp.break_even(-110), 110 / 210)
        self.assertIsNone(sp.decimal_odds(float("nan")))


class CurveTests(unittest.TestCase):
    @staticmethod
    def results(tails, width, games=20000):
        rng = np.random.default_rng(3)
        lines = rng.choice([-7.0, -3.0, 2.5, 6.5], games)
        return lines, np.rint(lines + width * rng.standard_t(tails, games))

    def test_the_fit_finds_how_wide_and_how_peaked_results_are(self):
        peaked = sp.fit_key_numbers(*self.results(6, 10.0))
        self.assertAlmostEqual(peaked["width"], 10.0, delta=0.4)
        self.assertLess(peaked["tails"], 9)
        plain = sp.fit_key_numbers(*self.results(1e6, 12.0))
        self.assertAlmostEqual(plain["width"], 12.0, delta=0.4)
        self.assertGreater(plain["tails"], 30)

    def test_covers_and_ranges_match_peaked_results(self):
        # What a single width cannot do: right near the line and right at the ends.
        lines, margins = self.results(6, 10.0)
        fit = sp.fit_key_numbers(lines, margins)
        at = lines == -3.0
        pmf = sp.margin_pmf(-3.0, fit)
        for low, high in ((-8, 2), (-13, 7), (15, 80), (-80, -25)):
            inside = (sp.MARGINS >= low) & (sp.MARGINS <= high)
            self.assertAlmostEqual(float(pmf[inside].sum()), float(((margins[at] >= low) & (margins[at] <= high)).mean()), delta=0.015)

    def test_the_middle_half_holds_half(self):
        for margin in (-16.0, -3.0, 0.0, 7.0):
            pmf = sp.margin_pmf(margin, FIT)
            low, high = sp.middle_half(pmf)
            inside = float(pmf[(sp.MARGINS >= low) & (sp.MARGINS <= high)].sum())
            self.assertGreaterEqual(inside, 0.5)
            self.assertLess(float(pmf[(sp.MARGINS > low) & (sp.MARGINS < high)].sum()), 0.5)

    def test_games_sharing_a_line_are_solved_once_and_keep_their_order(self):
        lines, shares = [6.5, -2.5, 6.5, 3.0], [0.5, 0.52, 0.48, 0.5]
        together = sp.market_margin(lines, shares, FIT)
        for margin, line, share in zip(together, lines, shares):
            self.assertAlmostEqual(margin, sp.market_margin(line, share, FIT)[0])

    def test_every_spread_reaches_an_80_percent_cover_on_both_sides(self):
        for line in (0.0, 3.0, -7.0, 16.5):
            ladder = sp.price_game(line, -110, -110, FIT)["ladder"]
            self.assertGreaterEqual(max(row[1] for row in ladder), 0.8)
            self.assertGreaterEqual(max(row[3] for row in ladder), 0.8)


class WeightTests(unittest.TestCase):
    def composite(self, slope):
        rng = np.random.default_rng(3)
        rows = []
        for _ in range(600):
            wp, line = float(rng.uniform(.2, .8)), float(rng.normal(0, 5))
            result = line + slope * (sp.implied_margin(wp) - line) + float(rng.normal(0, 10))
            rows.append(dict(spread_line=line, result=result, model_wp_no_home=wp, ready=True))
        return {"outer_predictions": rows}

    def test_weight_counts_only_when_its_interval_clears_zero(self):
        self.assertEqual(sp.earned_weight(self.composite(0.0))["used"], 0.0)
        self.assertGreater(sp.earned_weight(self.composite(0.8))["used"], 0.4)
        self.assertEqual(sp.earned_weight(None)["used"], 0.0)


def market(event, team, strike, yes, no):
    return dict(event_ticker=f"KXNFLSPREAD-{event}", ticker=f"KXNFLSPREAD-{event}-{team}{int(strike + .5)}",
                strike_type="greater", floor_strike=strike, yes_ask_dollars=yes, no_ask_dollars=no)


class KalshiTests(unittest.TestCase):
    KICKOFF = pd.Timestamp(MONDAY).to_pydatetime()
    MARKETS = [market("26DEC14PITJAC", "JAC", 3.5, "0.4500", "0.5700"),
               market("26DEC14PITJAC", "PIT", 2.5, "0.3000", "0.0000"),
               market("26OCT04PITJAC", "JAC", 6.5, "0.5000", "0.5200"),
               market("26DEC14KCBUF", "BUF", 3.5, "0.5000", "0.5200")]

    def test_yes_and_no_price_both_sides_from_the_home_line(self):
        rows = kalshi.spreads(self.MARKETS, "JAX", "PIT", self.KICKOFF)
        # JAX -3.5 costs 45c and PIT +3.5 57c; PIT -2.5 costs 30c and nobody offers JAX +2.5.
        self.assertEqual(rows, [[-2.5, None, 0.30], [3.5, 0.45, 0.57]])

    def test_prices_reach_the_page_but_not_the_ledger(self):
        first, _ = sp.build_payload(schedule(), now="2026-12-14T11:00:00Z", kalshi_markets=self.MARKETS)
        self.assertEqual(len(first["games"][0]["kalshi"]), 2)
        self.assertIsNotNone(first["kalshi_captured_utc"])
        _, new = sp.build_payload(schedule(monday_final=True), previous=first, now="2026-12-15T11:32:00Z")
        self.assertNotIn("kalshi", new[0])
        self.assertEqual(new[0]["kalshi_best"], first["games"][0]["kalshi_best"])
        self.assertNotIn("same_line", new[0])
        without, _ = sp.build_payload(schedule(), now="2026-12-14T11:00:00Z")
        self.assertIsNone(without["kalshi_captured_utc"])

    @staticmethod
    def margin(code, yes, event="26DEC14PITJAC"):
        return dict(event_ticker=f"KXNFLWINMARGIN-{event}", ticker=f"KXNFLWINMARGIN-{event}-{code}",
                    strike_type="custom", yes_ask_dollars=yes, no_ask_dollars="0.9000")

    def test_winning_margins_read_ranges_and_skip_ties_and_other_games(self):
        markets = self.MARKETS + [self.margin("JAC15PLUS", "0.2000"), self.margin("JAC7TO14", "0.2600"),
                                  self.margin("PIT1TO6", "0.1900"), self.margin("PIT7TO14", "1.0000"),
                                  self.margin("TIE", "0.0100"), self.margin("BUF1TO6", "0.2000", "26DEC14KCBUF")]
        self.assertEqual(kalshi.winning_margins(markets, "JAX", "PIT", self.KICKOFF), [
            {"side": "away", "from": 1, "to": 6, "price": 0.19},
            {"side": "home", "from": 7, "to": 14, "price": 0.26},
            {"side": "home", "from": 15, "to": None, "price": 0.20}])
        self.assertEqual(len(kalshi.spreads(markets, "JAX", "PIT", self.KICKOFF)), 2)
        page, _ = sp.build_payload(schedule(), now="2026-12-14T11:00:00Z", kalshi_markets=markets)
        self.assertEqual(len(page["games"][0]["margins"]), 3)
        self.assertTrue(all(0 < r["chance"] < 1 for r in page["games"][0]["margins"]))
        _, new = sp.build_payload(schedule(monday_final=True), previous=page, now="2026-12-15T11:32:00Z")
        self.assertNotIn("margins", new[0])

    def test_margin_history_counts_both_ends_from_each_side(self):
        games = pd.DataFrame({"spread_line": [7.0, -7.0, 7.0, -7.0, 7.0, 3.0], "margin": [7, -14, 15, 7, -6, 10]})
        ranges = [{"side": s, "from": a, "to": b, "price": .2}
                  for s in ("home", "away") for a, b in ((1, 6), (7, 14), (15, None))]
        # Favourites won by 7, 14, 15, -7 and -6.
        self.assertEqual([r["past"] for r in sp.margin_history(games, 7.0, ranges)], [0, 2, 1, 1, 1, 0])
        self.assertEqual([r["past"] for r in sp.margin_history(games, -7.0, ranges)], [1, 1, 0, 0, 2, 1])

    def test_range_chances_agree_with_the_spreads(self):
        game = sp.price_game(3.5, -110, -110, FIT)
        ranges = [{"side": s, "from": a, "to": b} for s in ("home", "away") for a, b in ((1, 6), (7, 14), (15, None))]
        got = {(r["side"], r["from"]): r["chance"] for r in sp.range_chances(game["margin"], FIT, ranges)}
        cover = {row[0]: (row[1], row[3]) for row in game["ladder"]}
        self.assertAlmostEqual(got["home", 1], cover[0.5][0] - cover[6.5][0], places=3)
        self.assertAlmostEqual(got["home", 7] + got["home", 15], cover[6.5][0], places=3)
        self.assertAlmostEqual(got["away", 1] + got["away", 7] + got["away", 15], cover[-0.5][1], places=3)

    def test_missing_margins_leave_the_spreads(self):
        def series(name):
            if name == kalshi.MARGIN_SERIES:
                raise OSError("rate limited")
            return self.MARKETS
        with mock.patch.object(kalshi, "fetch_series", series), mock.patch("sys.stderr"):
            self.assertEqual(kalshi.fetch_markets(), self.MARKETS)
        with mock.patch.object(kalshi, "fetch_series", lambda name: []):
            self.assertEqual(kalshi.fetch_markets(), [])


class BestKalshiTests(unittest.TestCase):
    def row(self, lines):
        row = dict(sp.price_game(3.0, -110, -110, FIT), kalshi=lines)
        return row, {at: (home, away) for at, home, _, away in row["ladder"]}

    def test_best_is_the_largest_edge_after_the_fee(self):
        row, ladder = self.row([[2.5, 0.60, 0.49], [3.5, 0.50, 0.57]])
        best = sp.best_kalshi(row)
        edges = {(side, line): 100 * (ladder[line][i] - kalshi.cost(price))
                 for line, *prices in row["kalshi"] for i, (side, price) in enumerate(zip(("home", "away"), prices))}
        self.assertEqual((best["side"], best["line"]), max(edges, key=edges.get))
        self.assertAlmostEqual(best["edge"], max(edges.values()), places=1)

    def test_same_line_history_pools_venues_but_not_lines(self):
        games = pd.DataFrame({"spread_line": [7.0, 7.0, -7.0, 6.5, 7.0], "margin": [10, 7, -20, 30, -3]})
        past = sp.same_line_history(games, 7.0)         # favourites won by 10, 7, 20 and -3
        self.assertEqual(past, sp.same_line_history(games, -7.0))
        self.assertEqual(past["games"], 4)
        self.assertEqual([dict(past["covered"])[at] for at in (3.5, 6.5, 7.5, 10.5)], [3, 3, 2, 1])
        self.assertEqual(sp.same_line_history(games, 3.0)["games"], 0)

    def test_cover_history_is_from_the_favourites_side(self):
        games = pd.DataFrame({"spread_line": [7.0, -7.0, 7.0, -7.0, 0.0], "margin": [10, -4, -3, -7, 9]})
        band, = sp.cover_history(games)                 # favourites won by 10, 4, -3 and 7
        covers = dict(map(tuple, band["covers"]))
        self.assertEqual((band["from"], band["games"]), (7, 4))
        self.assertEqual([covers[at] for at in (-3.5, 3.5, 6.5, 7.5)], [1.0, .75, .5, .25])

    def test_far_lines_missing_and_impossible_prices_are_left_out(self):
        self.assertIsNone(sp.best_kalshi(self.row([[6.5, 0.20, 0.20], [3.5, 0.10, None]])[0]))
        self.assertIsNone(sp.best_kalshi(dict(line=3.0)))


class RecentWinProbabilityTests(unittest.TestCase):
    def test_weights_recent_games_and_needs_three(self):
        games = pd.DataFrame({"week": [3, 1, 2], "home_team": ["LA", "LA", "SF"], "away_team": ["SF", "ARI", "LA"],
                              "home_wp": [0.9, 0.3, 0.4]})        # Rams: .3, .6, .9
        wp = team_form.recent_wp(games)
        w = [0.5 ** (2 / team_form.HALF_LIFE), 0.5 ** (1 / team_form.HALF_LIFE), 1]
        self.assertEqual(list(wp), ["LAR"])
        self.assertAlmostEqual(wp["LAR"], (.3 * w[0] + .6 * w[1] + .9) / sum(w), places=3)

    def test_against_the_spread_uses_only_this_season(self):
        games = pd.DataFrame({"season": [2025, 2026, 2026, 2026], "week": [1, 1, 2, 3], "home_team": ["SF", "SF", "LAR", "SF"],
                              "away_team": ["LAR"] * 2 + ["SF", "LAR"], "margin": [50, 10, 3, -4], "spread_line": [0, 7.0, -2.0, 2.0]})
        ats = team_form.recent_ats(games, 2026)                     # 49ers: +3, -5, -6
        w = [0.5 ** (2 / team_form.HALF_LIFE), 0.5 ** (1 / team_form.HALF_LIFE), 1]
        self.assertAlmostEqual(ats["SF"], (3 * w[0] - 5 * w[1] - 6) / sum(w), places=1)
        self.assertEqual(ats["LAR"], -ats["SF"])

    def test_figures_survive_a_refresh_and_never_move_the_price(self):
        before = sp.build_payload(schedule(), now="2026-12-13T12:00:00+00:00")[0]
        teams = {t: .5 for g in before["games"] for t in (g["home"], g["away"])}
        first = sp.build_payload(schedule(), now="2026-12-13T12:00:00+00:00", team_wp=teams)[0]
        again = sp.build_payload(schedule(), previous=first, now="2026-12-13T12:00:00+00:00")[0]
        self.assertEqual(again["games"][0]["recent_wp"], {"home": .5, "away": .5})
        for key in ("margin", "pick", "ladder"):
            self.assertEqual(first["games"][0].get(key), before["games"][0].get(key))


class HistoryTests(unittest.TestCase):
    def test_games_before_the_fit_count_as_past_covers_only(self):
        old = pd.DataFrame([dict(g, game_id="old" + g["game_id"], season=sp.FIT_FROM - 1, home_score=40.0)
                            for g in HISTORY[:600]])                      # every one a tie
        now = dict(now="2026-12-14T11:00:00Z", kalshi_markets=KalshiTests.MARKETS)
        without, _ = sp.build_payload(schedule(), **now)
        with_old, _ = sp.build_payload(pd.concat([schedule(), old]), **now)
        a, b = without["games"][0], with_old["games"][0]
        self.assertEqual((a["ladder"], without["method"]["games"]), (b["ladder"], with_old["method"]["games"]))
        self.assertEqual(without["calibration"], with_old["calibration"])
        self.assertGreater(b["same_line"]["games"], a["same_line"]["games"])
        self.assertEqual(b["fit_from"], sp.FIT_FROM)

    def test_playoff_games_are_priced_and_logged_but_are_not_history(self):
        season = schedule(monday_final=True).assign(game_type="REG")
        season.loc[season["game_id"] == "next", ["home_score", "away_score"]] = [20.0, 17.0]
        wild = dict(season.iloc[-1], game_id="wild", week=19, game_type="WC", home_team="JAX", away_team="BUF",
                    gameday="2027-01-16", gametime="16:30", spread_line=3.0, home_score=None, away_score=None)
        season = pd.concat([season, pd.DataFrame([wild])], ignore_index=True)
        before, _ = sp.build_payload(season, now="2027-01-14T12:00:00Z")
        self.assertEqual((before["week"], [g["game_id"] for g in before["games"]]), (19, ["wild"]))
        season.loc[season["game_id"] == "wild", ["home_score", "away_score"]] = [30.0, 10.0]
        after, new = sp.build_payload(season, previous=before, now="2027-01-18T12:00:00Z")
        self.assertEqual([r["game_id"] for r in new], ["wild"])
        self.assertEqual((after["week"], after["pick_record"]["games_priced"]), (None, 1))
        self.assertEqual(after["method"]["games"], before["method"]["games"])

    def test_the_loader_keeps_playoffs_only_when_asked(self):
        table = pd.DataFrame({"game_type": ["REG", "WC"], "home_team": ["LA", "SEA"], "away_team": ["SF", "LA"]})
        with mock.patch.dict(sys.modules, {"nflreadpy": mock.Mock(load_schedules=lambda seasons: table)}):
            self.assertEqual(list(ats_research.load_schedule([2026])["home_team"]), ["LAR"])
            self.assertEqual(list(ats_research.load_schedule([2026], playoffs=True)["away_team"]), ["SF", "LAR"])


class PayloadTests(unittest.TestCase):
    def test_a_monday_game_is_logged_after_the_week_rolls_over(self):
        first, new = sp.build_payload(schedule(), now="2026-12-14T11:00:00Z")
        self.assertEqual((first["week"], [g["game_id"] for g in first["games"]], new), (14, ["mon"], []))
        second, new = sp.build_payload(schedule(monday_final=True), previous=first, now="2026-12-15T11:32:00Z")
        self.assertEqual((second["week"], [g["game_id"] for g in second["games"]]), (15, ["next"]))
        self.assertEqual([r["game_id"] for r in new], ["mon"])
        _, again = sp.build_payload(schedule(monday_final=True), previous=second, ledger=new, now="2026-12-16T11:00:00Z")
        self.assertEqual(again, [])

    def test_frozen_rows_do_not_change_and_late_games_get_none(self):
        first, _ = sp.build_payload(schedule(), now="2026-12-14T11:00:00Z")
        moved = schedule()
        moved.loc[moved["game_id"] == "mon", "spread_line"] = 9.0
        second, _ = sp.build_payload(moved, previous=first, now="2026-12-15T02:00:00Z")
        self.assertEqual((second["games"][0]["line"], second["games"][0]["locked"]), (3.0, True))
        late, _ = sp.build_payload(schedule(), now="2026-12-15T02:00:00Z")
        self.assertEqual(late["games"], [])

    def test_unlisted_prices_are_flagged(self):
        payload, _ = sp.build_payload(schedule(monday_final=True), now="2026-12-16T11:00:00Z")
        self.assertFalse(payload["games"][0]["odds_listed"])
        self.assertEqual(payload["games"][0]["home_odds"], sp.DEFAULT_ODDS)

    def test_calibration_prices_a_season_from_earlier_ones(self):
        rows = {r["move"]: r for r in sp.calibration(sp.finished_games(schedule()))["rows"]}
        self.assertEqual(rows[0.0]["games"], 1000)     # 2017; 2015 and 2016 only train
        self.assertGreater(rows[-3.0]["cover_predicted"], rows[3.0]["cover_predicted"])

    def test_the_guide_is_checked_against_results(self):
        guide = sp.calibration(sp.finished_games(schedule()))["guide"]
        self.assertEqual(guide["games"], 1000)
        self.assertEqual(set(guide["checks"]), {"60%", "70%", "80%", "likeliest margin", "middle half"})
        for name, check in guide["checks"].items():
            self.assertAlmostEqual(check["said"], check["happened"], delta=0.05, msg=name)
        self.assertTrue(all(0.6 <= guide["checks"][k]["said"] < 0.9 for k in ("60%", "70%", "80%")))

    def test_guide_check_by_hand(self):
        # A curve that puts every result on favourite by 3 or by 10, evenly.
        pmf = np.where(np.isin(sp.MARGINS, (3, 10)), 0.5, 0.0)[None, :].repeat(2, axis=0)
        out = sp.guide_check(pmf, np.array([6.5, 6.5]), np.array([3.0, 10.0]))
        self.assertEqual(set(out["check"]), {"likeliest margin", "middle half"})       # no line is 60-90% likely
        ranges = out[out["check"] == "likeliest margin"]
        self.assertEqual((list(ranges["said"]), list(ranges["happened"])), ([0.5, 0.5], [True, False]))
        self.assertTrue(out[out["check"] == "middle half"]["happened"].all())

    def test_pick_em_games_stay_out_of_the_guide_check(self):
        games = sp.finished_games(schedule())
        even = games[games["season"] == 2017].head(50).assign(spread_line=0.0)
        guide = sp.calibration(pd.concat([games, even]))["guide"]
        self.assertEqual(guide["games"], 1000)

    def test_publish_logs_a_retired_pick_left_behind(self):
        old = dict(game_id="mon", nflverse_game_id="mon", model=sp.RETIRED_MODEL, season=2026, week=14, home="JAX",
                   away="PIT", kickoff_utc=MONDAY, line=6.0, model_side="PIT", model_side_sign=-1, locked=False)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "latest.json").write_text(json.dumps({"games": [old]}))
            for _ in range(2):
                payload, logged = sp.publish(folder, schedule(monday_final=True), now="2026-12-15T11:32:00Z")
            self.assertEqual((payload["retired_record"]["losses"], logged), (1, 0))
            self.assertEqual(len(sp.read_ledger(Path(folder) / "ledger.jsonl")), 1)
            self.assertTrue((Path(folder) / "latest.csv").exists())


if __name__ == "__main__":
    unittest.main()
