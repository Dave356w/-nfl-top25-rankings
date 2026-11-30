from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import sleeper_qb_blend as sqb  # noqa: E402

TEAMS = ["AAA", "BBB", "CCC", "DDD"]


def synthetic_games(seasons=(2005, 2006, 2007), weeks=8, seed=0, qb_effect=None):
    """Round-robin games; pass EPA = team base + starter effect + noise. Team AAA swaps QB in its last season."""
    rng = np.random.default_rng(seed)
    qb_effect = qb_effect or {"qa": 0.25, "qa2": -0.25, "qb": 0.0, "qc": 0.0, "qd": 0.0}
    starter = {"AAA": "qa", "BBB": "qb", "CCC": "qc", "DDD": "qd"}
    rows = []
    for season in seasons:
        for week in range(1, weeks + 1):
            pairs = [("AAA", "BBB"), ("CCC", "DDD")] if week % 2 else [("AAA", "CCC"), ("BBB", "DDD")]
            for home, away in pairs:
                hq = "qa2" if home == "AAA" and season == seasons[-1] else starter[home]
                aq = "qa2" if away == "AAA" and season == seasons[-1] else starter[away]
                hp, ap = qb_effect[hq] + rng.normal(0, .1), qb_effect[aq] + rng.normal(0, .1)
                rows.append(dict(season=season, week=week, game_id=f"{season}_{week}_{away}_{home}",
                                 home_team=home, away_team=away, home_qb=hq, away_qb=aq,
                                 h_pepa=hp, a_pepa=ap, h_repa=rng.normal(-.05, .1), a_repa=rng.normal(-.05, .1),
                                 home_score=float(round(22 + 40 * hp)), away_score=float(round(20 + 40 * ap))))
    return pd.DataFrame(rows)


class TeamStrengthTests(unittest.TestCase):
    def test_takes_top_players_per_position_and_def(self):
        rows = ([{"team": "LA", "pos": "QB", "fp": 20}, {"team": "LA", "pos": "QB", "fp": 5}]
                + [{"team": "LA", "pos": "RB", "fp": v} for v in (12, 8, 3)]
                + [{"team": "LA", "pos": "WR", "fp": v} for v in (14, 10, 9, 2)]
                + [{"team": "LA", "pos": "TE", "fp": v} for v in (6, 1)]
                + [{"team": "LA", "pos": "DEF", "fp": 7}, {"team": "LA", "pos": "K", "fp": 9}])
        st = sqb.team_strength(rows)
        self.assertEqual(set(st), {"LAR"})                       # nflverse/Sleeper codes normalised
        self.assertAlmostEqual(st["LAR"]["off"], 20 + 12 + 8 + 14 + 10 + 9 + 6)
        self.assertAlmostEqual(st["LAR"]["def"], 7)


class SleeperMarginTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame([dict(season=s, week=1, home_team=h, away_team=a, home_score=hs, away_score=as_)
                                   for s in (2021, 2022) for h, a, hs, as_ in (("AAA", "BBB", 30, 10), ("CCC", "DDD", 17, 20))])
        st = {"AAA": {"off": 90, "def": 8}, "BBB": {"off": 60, "def": 5},
              "CCC": {"off": 75, "def": 6}, "DDD": {"off": 80, "def": 7}}
        self.strengths = {(2021, 1): st, (2022, 1): st}

    def test_first_season_has_no_model_and_later_seasons_ignore_their_own_results(self):
        m = sqb.sleeper_margins(self.games, self.strengths)
        self.assertTrue(m[self.games.season.eq(2021)].isna().all())
        self.assertTrue(m[self.games.season.eq(2022)].notna().all())
        changed = self.games.copy()
        changed.loc[changed.season.eq(2022), "home_score"] = 0
        pd.testing.assert_series_equal(m, sqb.sleeper_margins(changed, self.strengths))


class FilterTests(unittest.TestCase):
    def test_qb_ratings_separate_starters_and_new_qb_starts_at_prior(self):
        games = synthetic_games()
        params = dict(sqb.QB_FILTER)
        out = sqb.run_filters(games, qb_params=params)
        last = games.season.eq(2007) & games.week.eq(8)
        # AAA's new QB is worse: its expected pass EPA falls below its old level
        early = out.loc[games.season.eq(2006) & games.week.eq(8) & games.home_team.eq("AAA"), "h_pass"].iloc[0]
        late = out.loc[last & (games.home_team.eq("AAA") | games.away_team.eq("AAA"))]
        late_val = late.h_pass.iloc[0] if games.loc[late.index[0], "home_team"] == "AAA" else late.a_pass.iloc[0]
        self.assertLess(late_val, early)
        first_new = games.index[(games.home_qb.eq("qa2") | games.away_qb.eq("qa2"))][0]
        rating = out.loc[first_new, "h_qb_rating" if games.loc[first_new, "home_qb"] == "qa2" else "a_qb_rating"]
        self.assertAlmostEqual(rating, params["m_new"])

    def test_no_lookahead_and_unplayed_games_do_not_update(self):
        games = synthetic_games()
        base = sqb.run_filters(games)
        cut = games.season.eq(2006) & games.week.eq(4)
        changed = games.copy()
        changed.loc[cut, ["h_pepa", "a_pepa"]] += 5.0
        after = sqb.run_filters(changed)
        upto = (games.season < 2006) | (games.season.eq(2006) & games.week.le(4))
        pd.testing.assert_frame_equal(base[upto], after[upto])
        self.assertFalse(np.allclose(base[~upto].h_pass, after[~upto].h_pass))
        unplayed = games.copy()
        unplayed.loc[cut, ["h_pepa", "a_pepa", "h_repa", "a_repa"]] = np.nan
        skipped = sqb.run_filters(unplayed)
        self.assertTrue(skipped.loc[cut].notna().all().all())         # still predicted
        dropped = sqb.run_filters(games[~cut]).loc[games.index[~cut]]
        nxt = games.season.eq(2006) & games.week.eq(5)
        np.testing.assert_allclose(skipped.loc[nxt].to_numpy(float), dropped.loc[nxt].to_numpy(float))


class BlendTests(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(3)
        rows = []
        for season in (2022, 2023):
            for week in range(1, 18):
                for k in range(16):
                    s, q = rng.normal(0, 5), rng.normal(0, 4)
                    margin = 1.5 + .6 * s + .5 * q + rng.normal(0, 12)
                    rows.append(dict(season=season, week=week, sleeper=s, qb=q,
                                     home_score=24 + max(margin, -24) / 2, away_score=24 - max(margin, -24) / 2))
        return pd.DataFrame(rows)

    def test_walk_forward_ignores_current_week_and_needs_min_games(self):
        g = self.frame()
        out, last = sqb.blend(g)
        week1 = g.season.eq(2022) & g.week.eq(1)
        self.assertTrue(out.loc[week1, "blend_margin"].isna().all())
        self.assertEqual(last["through"], [2023, 16])
        target = g.season.eq(2023) & g.week.eq(5)
        changed = g.copy()
        changed.loc[target, "home_score"] += 30
        out2, _ = sqb.blend(changed)
        upto = g.season.lt(2023) | g.week.le(5)
        pd.testing.assert_frame_equal(out[upto], out2[upto])
        self.assertTrue(out.loc[g.season.eq(2023), "p_home"].between(0, 1).all())

    def test_logistic_recovers_parameters(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 20000)
        y = (rng.random(20000) < 1 / (1 + np.exp(-(-0.2 + 1.3 * x)))).astype(float)
        w = sqb.fit_logistic(x, y)
        self.assertAlmostEqual(w[0], -0.2, delta=0.05)
        self.assertAlmostEqual(w[1], 1.3, delta=0.06)


class StarterTests(unittest.TestCase):
    def test_defaults_to_last_starter_and_overrides_by_name(self):
        g = pd.DataFrame([dict(season=2026, week=1, home_team="KC", away_team="BUF", home_qb="id_pm", away_qb="id_ja"),
                          dict(season=2026, week=2, home_team="NYJ", away_team="KC", home_qb="id_at", away_qb="id_pm"),
                          dict(season=2026, week=3, home_team="BUF", away_team="NYJ", home_qb=np.nan, away_qb=np.nan),
                          dict(season=2026, week=3, home_team="KC", away_team="LV", home_qb=np.nan, away_qb=np.nan)])
        names = {"id_pm": "Patrick Mahomes", "id_ja": "Josh Allen", "id_at": "Aaron Test", "id_cr": "Cooper Rush"}
        out = sqb.expected_starters(g, {"nyj": "cooper rush", "LV": "Brand New"}, names)
        self.assertEqual(out.loc[2, "home_qb"], "id_ja")        # most recent starter
        self.assertEqual(out.loc[2, "away_qb"], "id_cr")        # override, matched by name
        self.assertEqual(out.loc[3, "home_qb"], "id_pm")
        self.assertEqual(out.loc[3, "away_qb"], "new:brand new")  # unknown QB -> new-QB prior
        self.assertEqual(out.loc[0, "home_qb"], "id_pm")        # recorded starters untouched


class MarketAndScoringTests(unittest.TestCase):
    def test_no_vig_and_grading(self):
        p = sqb.no_vig_home(np.array([-150.0]), np.array([130.0]))[0]
        self.assertAlmostEqual(p, (1 / (1 + 100 / 150)) / (1 / (1 + 100 / 150) + 1 / 2.3), places=9)
        frame = pd.DataFrame(dict(blend_margin=[5.0, -2.0, 1.0], p_home=[.65, .45, .52], line=[3.0, -1.0, 1.0],
                                  home_score=[27, 10, 20], away_score=[20, 17, 19],
                                  home_moneyline=[-150, 110, -120], away_moneyline=[130, -130, 100]))
        sc = sqb.score(frame)
        # game 1: margin 5 > line 3 -> home, won by 7 -> W; game 2: -2 < -1 -> away, home lost by 7 -> W;
        # game 3: edge 0 -> favourite (home, line +1), won by 1 -> push
        self.assertEqual((sc["ats_raw"]["wins"], sc["ats_raw"]["losses"], sc["ats_raw"]["pushes"]), (2, 0, 1))
        self.assertEqual(sc["games"], 3)
        self.assertEqual(sc["moneyline"]["games"], 3)
        vb = sqb.value_bets([.9], [-150], [130], [True], 0.0)
        self.assertEqual(vb["bets"], 1)
        self.assertAlmostEqual(vb["roi"], 100 / 150, places=4)


if __name__ == "__main__":
    unittest.main()
