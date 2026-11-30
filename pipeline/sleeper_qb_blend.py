"""Sleeper + QB blend: research model for game margins and win probabilities.

Experimental research, not betting advice. Walk-forward backtests (2023 to
2026 week 12) show no demonstrated edge against the closing line.

The model has four steps; every number for a game uses only games played
before that game's week.

1. Sleeper margin. Each team's offense strength is the sum of its top
   QB1/RB2/WR3/TE1 Sleeper half-PPR projections, its defense strength is its
   DEF projection. Team points = const + a * own offense + b * opponent DEF,
   a ridge fit on earlier seasons only (no home-field term). Margin = home
   points - away points. This is the retired ATS-page points model.
2. QB margin. Two joint, opponent-adjusted Kalman filters over nflverse team
   stats:
     pass EPA/dropback(i vs j) = mu + qb[starter of i] + off[i] + def[j] + e
     rush EPA/carry(i vs j)    = mu + off[i] + def[j] + e
   QB states follow the player across seasons and teams; a QB never seen
   starts at a below-average prior. Filter settings were tuned once on
   2006-2021 one-step-ahead likelihood and are frozen here. Team points =
   OLS on (expected pass EPA, expected rush EPA) fitted on earlier seasons.
3. Blend. margin = c + w1 * Sleeper + w2 * QB, OLS on all earlier games from
   2022 (Sleeper's history), refitted every week. The intercept restores
   home field, which neither input carries.
4. Calibration. P(home win) = logistic(a + b * margin / 10), fitted every
   week on earlier games' in-sample blend margins.

The starter for a game already played is nflverse's recorded starter (the
actual one, a best case for pregame knowledge). For a game not yet played it
is the team's most recent starter unless overridden.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import ats_research as ats
from pipeline.showdown_backtest import _team

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "model" / "sleeper_qb_blend"
CACHE_DIR = ROOT / "backtest_cache" / "sleeper_qb_blend"

SCHEMA = 1
STATS_FIRST_SEASON = 2005      # filters start here; 2005 is burn-in
POINTS_FIRST_SEASON = 2006     # first season the EPA-to-points fit trains on
SLEEPER_FIRST_SEASON = 2021    # first season of Sleeper weekly projections used
BLEND_FIRST_SEASON = 2022      # first season with a walk-forward Sleeper margin
MIN_BLEND_GAMES = 200
TAKE = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}
SLEEPER_RIDGE = 1.0
LOGIT_RIDGE = 1e-3
VALUE_THRESHOLDS = (0.0, 0.03, 0.05)

# Frozen filter settings (tuned on 2006-2021). Variances are multiples of the
# per-game observation variance of the filtered quantity.
QB_FILTER = dict(r=0.8, q_t=0.002, s_t=0.02, rho_t=0.5,
                 q_q=1e-5, s_q=0.01, rho_q=0.95, m_new=-0.10, v_new=0.15)
RUSH_FILTER = dict(r=0.95, q=0.0003, s=0.03, rho=0.5)

DISCLAIMER = ("Experimental model research. No demonstrated edge: against the closing "
              "line the blend covers about 50.6% (2023-2026), below the 52.4% needed to "
              "break even, and its win probabilities were worse than the market's in "
              "2024 and 2025. Not betting advice.")


# ------------------------------------------------------------ Sleeper margin
def team_strength(rows) -> dict:
    """{team: {"off": top QB1/RB2/WR3/TE1 FP sum, "def": DEF FP}} from projection rows.

    rows: iterable of dicts or a frame with team, pos, fp."""
    frame = pd.DataFrame(rows, columns=["team", "pos", "fp"]) if not isinstance(rows, pd.DataFrame) \
        else rows[["team", "pos", "fp"]].copy()
    frame["team"] = frame["team"].map(_team)
    frame["fp"] = pd.to_numeric(frame["fp"], errors="coerce")
    frame = frame[frame["fp"].notna() & frame["fp"].gt(0) & frame["team"].ne("")]
    out = {}
    for team, group in frame.groupby("team"):
        off = sum(float(group.loc[group.pos.eq(pos), "fp"].nlargest(n).sum()) for pos, n in TAKE.items())
        out[team] = {"off": off, "def": float(group.loc[group.pos.eq("DEF"), "fp"].sum())}
    return out


def fit_points_model(team_games: pd.DataFrame, ridge: float = SLEEPER_RIDGE) -> dict:
    """Ridge fit of points on own offense and opponent DEF (intercept unpenalised)."""
    x = np.column_stack([np.ones(len(team_games)), team_games["off"], team_games["opp_def"]])
    penalty = np.eye(3) * ridge
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ team_games["pts"].to_numpy(float))
    return {"const": float(beta[0]), "off": float(beta[1]), "opp_def": float(beta[2])}


def predict_points(coef: dict, off, opp_def):
    return coef["const"] + coef["off"] * np.asarray(off, float) + coef["opp_def"] * np.asarray(opp_def, float)


def sleeper_margins(games: pd.DataFrame, strengths: dict) -> pd.Series:
    """Walk-forward Sleeper margin per game: each season scored by a fit on earlier seasons.

    games: season, week, home_team, away_team, home_score, away_score.
    strengths: {(season, week): team_strength(...)}."""
    rows = []
    for g in games.itertuples():
        st = strengths.get((int(g.season), int(g.week))) or {}
        h, a = st.get(g.home_team), st.get(g.away_team)
        if h and a and h["def"] and a["def"]:
            rows.append((g.Index, int(g.season), h["off"], a["off"], h["def"], a["def"],
                         g.home_score, g.away_score))
    s = pd.DataFrame(rows, columns=["idx", "season", "home_off", "away_off", "home_def", "away_def",
                                    "home_score", "away_score"])
    out = pd.Series(np.nan, index=games.index, dtype=float)
    for season in sorted(s.season.unique()):
        train = s[(s.season < season) & s.home_score.notna()]
        if train.empty:
            continue
        stacked = pd.DataFrame({"off": np.r_[train.home_off, train.away_off],
                                "opp_def": np.r_[train.away_def, train.home_def],
                                "pts": np.r_[train.home_score, train.away_score]})
        coef = fit_points_model(stacked)
        test = s[s.season == season]
        margin = (predict_points(coef, test.home_off, test.away_def)
                  - predict_points(coef, test.away_off, test.home_def))
        out.loc[test.idx.to_numpy()] = margin
    return out


# ------------------------------------------------------------ Kalman filters
class JointFilter:
    """Opponent-adjusted linear Kalman filter over teams, with optional player states.

    State: [mu, player_0..player_{P-1}, off_0..off_{T-1}, def_0..def_{T-1}].
    An observation for team i (player k) against team j is mu + player_k + off_i + def_j.
    Teams: random walk with weekly variance q, and at each new season deviations
    shrink by rho and gain variance s. Players: the same with q_p/s_p/rho_p,
    shrinking toward the new-player prior m_new; only players already seen
    accrue process variance. All variances are in observation units."""

    def __init__(self, n_teams, mu0, mu_sd, *, r, q, s, rho, init_var,
                 n_players=0, q_p=0.0, s_p=0.0, rho_p=1.0, m_new=0.0, v_new=0.0):
        self.T, self.P_n = n_teams, n_players
        n = 1 + n_players + 2 * n_teams
        self.x = np.zeros(n)
        self.x[0] = mu0
        self.x[1:1 + n_players] = m_new
        self.P = np.zeros((n, n))
        self.P[0, 0] = mu_sd ** 2
        players = np.arange(1, 1 + n_players)
        self.P[players, players] = v_new
        self.teams = np.arange(1 + n_players, n)
        self.P[self.teams, self.teams] = init_var
        self.r, self.q, self.s, self.rho = r, q, s, rho
        self.q_p, self.s_p, self.rho_p, self.m_new = q_p, s_p, rho_p, m_new
        self.seen = np.zeros(n_players, bool)

    def _seen_idx(self):
        return 1 + np.flatnonzero(self.seen)

    def new_season(self):
        t = self.teams
        self.x[t] *= self.rho
        self.P[:, t] *= self.rho
        self.P[t, :] *= self.rho
        self.P[t, t] += self.s
        sq = self._seen_idx()
        if len(sq):
            self.x[sq] = self.m_new + self.rho_p * (self.x[sq] - self.m_new)
            self.P[:, sq] *= self.rho_p
            self.P[sq, :] *= self.rho_p
            self.P[sq, sq] += self.s_p

    def new_week(self):
        self.P[self.teams, self.teams] += self.q
        sq = self._seen_idx()
        self.P[sq, sq] += self.q_p

    def design(self, obs) -> np.ndarray:
        """obs: list of (team, opponent, player or None) indices."""
        H = np.zeros((len(obs), len(self.x)))
        for k, (i, j, p) in enumerate(obs):
            H[k, 0] = 1.0
            H[k, 1 + self.P_n + i] = 1.0
            H[k, 1 + self.P_n + self.T + j] = 1.0
            if p is not None:
                H[k, 1 + p] = 1.0
        return H

    def predict(self, obs) -> np.ndarray:
        return self.design(obs) @ self.x if obs else np.empty(0)

    def player_rating(self, p) -> float:
        return float(self.x[1 + p])

    def update(self, obs, values) -> None:
        if not obs:
            return
        H = self.design(obs)
        z = np.asarray(values, float)
        S = H @ self.P @ H.T + np.eye(len(z)) * self.r
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ (z - H @ self.x)
        self.P = self.P - K @ H @ self.P
        self.P = (self.P + self.P.T) / 2
        for _, _, p in obs:
            if p is not None:
                self.seen[p] = True


def run_filters(games: pd.DataFrame, qb_params=QB_FILTER, rush_params=RUSH_FILTER) -> pd.DataFrame:
    """One-step-ahead expected pass and rush EPA for every game, played or not.

    games (sorted by season, week): season, week, home_team, away_team, home_qb,
    away_qb, h_pepa, a_pepa, h_repa, a_repa (NaN for games not yet played).
    Each week is predicted from states filtered through the previous week only;
    unplayed games are predicted but never update the filters."""
    teams = sorted(set(games.home_team) | set(games.away_team))
    tix = {t: k for k, t in enumerate(teams)}
    qbs = sorted(set(games.home_qb.dropna()) | set(games.away_qb.dropna()))
    qix = {q: k for k, q in enumerate(qbs)}
    played = games.h_pepa.notna() & games.a_pepa.notna()
    # Scales and the rush starting mean come from the first (burn-in) season only, so no
    # later game can move an earlier prediction.
    first = games.season.eq(games.season.min()) & played
    pv = float(np.nanvar(np.r_[games.h_pepa[first], games.a_pepa[first]]))
    rv = float(np.nanvar(np.r_[games.h_repa[first], games.a_repa[first]]))
    rush_mu = float(np.nanmean(np.r_[games.h_repa[first], games.a_repa[first]]))
    qp, rp = qb_params, rush_params
    fp = JointFilter(len(teams), 0.04, 0.01, r=qp["r"] * pv, q=qp["q_t"] * pv, s=qp["s_t"] * pv,
                     rho=qp["rho_t"], init_var=2 * qp["s_t"] * pv, n_players=len(qbs),
                     q_p=qp["q_q"] * pv, s_p=qp["s_q"] * pv, rho_p=qp["rho_q"],
                     m_new=qp["m_new"], v_new=qp["v_new"] * pv)
    fr = JointFilter(len(teams), rush_mu, 0.1 * abs(rush_mu), r=rp["r"] * rv, q=rp["q"] * rv,
                     s=rp["s"] * rv, rho=rp["rho"], init_var=2 * rp["s"] * rv)
    out = pd.DataFrame(index=games.index, columns=["h_pass", "a_pass", "h_rush", "a_rush",
                                                   "h_qb_rating", "a_qb_rating"], dtype=float)
    last = None
    for (season, _week), wk in games.groupby(["season", "week"], sort=True):
        if last is not None:
            if season != last:
                fp.new_season(); fr.new_season()
            fp.new_week(); fr.new_week()
        last = season
        pobs, robs, pvals, rvals = [], [], [], []
        for g in wk.itertuples():
            h, a = tix[g.home_team], tix[g.away_team]
            hq = qix.get(g.home_qb) if isinstance(g.home_qb, str) else None
            aq = qix.get(g.away_qb) if isinstance(g.away_qb, str) else None
            ph, pa = fp.predict([(h, a, hq), (a, h, aq)])
            rh, ra = fr.predict([(h, a, None), (a, h, None)])
            out.loc[g.Index] = [ph, pa, rh, ra,
                                fp.player_rating(hq) if hq is not None else np.nan,
                                fp.player_rating(aq) if aq is not None else np.nan]
            if played[g.Index]:
                pobs += [(h, a, hq), (a, h, aq)]; pvals += [g.h_pepa, g.a_pepa]
                robs += [(h, a, None), (a, h, None)]; rvals += [g.h_repa, g.a_repa]
        fp.update(pobs, pvals)
        fr.update(robs, rvals)
    return out


def qb_margins(games: pd.DataFrame, filt: pd.DataFrame) -> pd.Series:
    """Walk-forward QB margin: team points = OLS(expected pass EPA, expected rush EPA),
    fitted on seasons from POINTS_FIRST_SEASON up to the season before."""
    n = len(games)
    tg = pd.DataFrame({"season": np.r_[games.season, games.season],
                       "pts": np.r_[games.home_score, games.away_score],
                       "pass": np.r_[filt.h_pass, filt.a_pass],
                       "rush": np.r_[filt.h_rush, filt.a_rush]})
    pred = np.full(2 * n, np.nan)
    for season in sorted(tg.season.unique()):
        train = tg[(tg.season >= POINTS_FIRST_SEASON) & (tg.season < season) & tg.pts.notna()]
        if len(train) < 100:
            continue
        X = np.column_stack([np.ones(len(train)), train["pass"], train["rush"]])
        beta = np.linalg.lstsq(X, train.pts.to_numpy(float), rcond=None)[0]
        test = (tg.season == season).to_numpy()
        pred[test] = np.column_stack([np.ones(test.sum()), tg.loc[test, "pass"], tg.loc[test, "rush"]]) @ beta
    return pd.Series(pred[:n] - pred[n:], index=games.index)


# ------------------------------------------------------------ blend + calibration
def fit_logistic(x, y, ridge: float = LOGIT_RIDGE, iters: int = 50) -> np.ndarray:
    """Newton-fit [a, b] of P(y=1) = 1 / (1 + exp(-(a + b x))), slope lightly penalised."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(2)
    pen = np.diag([0.0, ridge])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        grad = X.T @ (p - y) + 2 * pen @ w
        hess = X.T @ (X * (p * (1 - p))[:, None]) + 2 * pen
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def logistic(w, x):
    return 1 / (1 + np.exp(-(w[0] + w[1] * np.asarray(x, float))))


def blend(games: pd.DataFrame, min_games: int = MIN_BLEND_GAMES) -> tuple[pd.DataFrame, dict]:
    """Weekly walk-forward blend and calibration.

    games: season, week, sleeper, qb, home_score, away_score. For each week, the
    OLS weights and the logistic are fitted on games from earlier weeks that have
    both margins and a final score. Returns (frame with blend_margin, p_home,
    w_const, w_sleeper, w_qb, cal_a, cal_b; the last fit's parameters)."""
    out = pd.DataFrame(index=games.index, columns=["blend_margin", "p_home", "w_const", "w_sleeper",
                                                   "w_qb", "cal_a", "cal_b"], dtype=float)
    ok = games.sleeper.notna() & games.qb.notna()
    done = ok & games.home_score.notna() & games.away_score.notna()
    actual = games.home_score - games.away_score
    last = {}
    for (season, week), wk in games[ok].groupby(["season", "week"], sort=True):
        prior = done & ((games.season < season) | ((games.season == season) & (games.week < week)))
        prior &= games.season >= BLEND_FIRST_SEASON
        if prior.sum() < min_games:
            continue
        tr = games[prior]
        X = np.column_stack([np.ones(len(tr)), tr.sleeper, tr.qb])
        beta = np.linalg.lstsq(X, actual[prior].to_numpy(float), rcond=None)[0]
        fitted = X @ beta
        decided = actual[prior].to_numpy() != 0
        cal = fit_logistic(fitted[decided] / 10, (actual[prior].to_numpy()[decided] > 0).astype(float))
        m = beta[0] + beta[1] * wk.sleeper + beta[2] * wk.qb
        out.loc[wk.index] = np.column_stack([m, logistic(cal, m / 10),
                                             np.tile(np.r_[beta, cal], (len(wk), 1))])
        last = {"through": [int(season), int(week) - 1], "training_games": int(prior.sum()),
                "margin": {"const": float(beta[0]), "sleeper": float(beta[1]), "qb": float(beta[2])},
                "calibration": {"a": float(cal[0]), "b_per_10_points": float(cal[1])}}
    return out, last


# ------------------------------------------------------------ market and grading
def decimal_odds(american):
    a = np.asarray(american, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def no_vig_home(home_ml, away_ml):
    ih, ia = 1 / decimal_odds(home_ml), 1 / decimal_odds(away_ml)
    return ih / (ih + ia)


def ats_pick(margin: float, line: float, mapped: bool = False) -> int:
    """+1 home, -1 away; zero edge takes the favourite (the page's rule)."""
    m = ats.mapped_margin(margin) if mapped else margin
    return ats.model_side(m, line)


def _record(results) -> dict:
    rec = ats.record([r for r in results if r])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}


def value_bets(p_home, home_ml, away_ml, home_win, threshold: float) -> dict:
    p = np.asarray(p_home, float)
    dh, da = decimal_odds(home_ml), decimal_odds(away_ml)
    evh, eva = p * dh - 1, (1 - p) * da - 1
    side = np.where((evh > threshold) & (evh >= eva), 1, np.where(eva > threshold, -1, 0))
    hw = np.asarray(home_win, bool)
    pay = np.where(side == 1, np.where(hw, dh - 1, -1), np.where(side == -1, np.where(~hw, da - 1, -1), 0))
    pay = pay[side != 0]
    return {"threshold": threshold, "bets": int(len(pay)),
            "roi": round(float(pay.mean()), 4) if len(pay) else None,
            "roi_ci95": round(float(1.96 * pay.std(ddof=1) / math.sqrt(len(pay))), 4) if len(pay) > 1 else None}


def score(frame: pd.DataFrame) -> dict:
    """Backtest summary for graded games with a blend margin.

    frame: blend_margin, p_home, line, home_score, away_score, home_moneyline, away_moneyline."""
    d = frame[frame.blend_margin.notna() & frame.home_score.notna() & frame.line.notna()]
    actual = (d.home_score - d.away_score).to_numpy(float)
    raw = [ats.grade(ats_pick(m, l), a, l) for m, l, a in zip(d.blend_margin, d.line, actual)]
    mapped = [ats.grade(ats_pick(m, l, True), a, l) for m, l, a in zip(d.blend_margin, d.line, actual)]
    nz = actual != 0
    out = {"games": int(len(d)), "ats_raw": _record(raw), "ats_mapped": _record(mapped),
           "winners": round(float((np.sign(d.blend_margin.to_numpy()[nz]) == np.sign(actual[nz])).mean()), 4) if nz.any() else None,
           "spread_winners": round(float((np.sign(d.line.to_numpy()[nz]) == np.sign(actual[nz])).mean()), 4) if nz.any() else None,
           "margin_mae": round(float(np.abs(d.blend_margin.to_numpy() - actual).mean()), 3) if len(d) else None,
           "spread_mae": round(float(np.abs(d.line.to_numpy() - actual).mean()), 3) if len(d) else None}
    m = d[nz & d.home_moneyline.notna().to_numpy() & d.away_moneyline.notna().to_numpy()]
    if len(m):
        y = (m.home_score > m.away_score).to_numpy(float)
        p = np.clip(m.p_home.to_numpy(float), 1e-6, 1 - 1e-6)
        mk = no_vig_home(m.home_moneyline, m.away_moneyline)
        ll = lambda q: float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
        out["moneyline"] = {
            "games": int(len(m)),
            "log_loss": round(ll(p), 4), "market_log_loss": round(ll(mk), 4),
            "brier": round(float(((p - y) ** 2).mean()), 4), "market_brier": round(float(((mk - y) ** 2).mean()), 4),
            "value_bets": [value_bets(p, m.home_moneyline, m.away_moneyline, y == 1, t) for t in VALUE_THRESHOLDS]}
    return out


# ------------------------------------------------------------ starters
def expected_starters(games: pd.DataFrame, overrides: dict | None = None, names: dict | None = None) -> pd.DataFrame:
    """Fill home_qb/away_qb for games without a recorded starter.

    Default: the team's most recent recorded starter before that game. overrides:
    {team: QB name or nflverse id}; a name is matched case-insensitively against
    `names` ({id: name}); an unknown name becomes a new QB (id "new:<name>"),
    who starts at the new-QB prior."""
    games = games.copy()
    overrides = {_team(k): v for k, v in (overrides or {}).items()}
    by_name = {str(n).lower(): i for i, n in (names or {}).items()}
    last = {}
    for g in games.sort_values(["season", "week"]).itertuples():
        for side, team in (("home", g.home_team), ("away", g.away_team)):
            col = f"{side}_qb"
            current = getattr(g, col)
            if isinstance(current, str) and current:
                last[team] = current
                continue
            choice = overrides.get(team)
            if choice:
                qid = choice if choice in (names or {}) else by_name.get(str(choice).lower(), f"new:{str(choice).lower()}")
            else:
                qid = last.get(team)
            games.at[g.Index, col] = qid
    return games
