"""Spread pricing page: what a point spread is worth at a given number and price.

This is research, not betting advice. Three steps per game:

1. Margin. The market's own margin: the value at which the nflverse line is
   fair at its own two prices with the bookmaker's cut removed. A model may move
   it, margin += w * (model - margin), but only with the weight w it has earned
   on finished games (see earned_weight); until then w is 0.
2. Key numbers. Final margins pile up on 3, 7, 6, 10 and 14. A Student t curve
   around the margin, which has a sharper peak and longer ends than a normal
   one, is reweighted by how often each absolute margin occurred in finished
   games since FIT_FROM. That gives the chance of any line and any range of
   winning margins.
3. Price. A side is picked only if its expected value at the offered price is
   above zero. At the market's own line and price that cannot happen while w is
   0, so "no pick" is the normal state; value has to come from a better number
   or price elsewhere, which the page's checker looks up in `ladder`.

Lines are positive when the home team is favoured (nflverse spread_line).
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import stdtr

from pipeline import kalshi, team_form
from pipeline.ats_research import (
    MARGIN_WP, MODEL_NAME as RETIRED_MODEL, _finite, _grade_ledger, append_ledger,
    grade, implied_margin, kickoff_utc, read_ledger, record,
)

# ---------------------------------------------------------------- config
SCHEMA = 3
MODEL_NAME = "Market margin + key numbers"
FIRST_SEASON = 2001        # first season of past covers
FIT_FROM = 2015            # first season behind the chances; results used to land further from the line
CALIBRATION_FROM = 2017    # first season with two earlier ones to fit on
DEFAULT_ODDS = -110
PSEUDO_GAMES = 10.0        # shrinks each margin's key-number factor toward 1
WEIGHT_Z = 2.576           # 99% interval: the weight is looked at every week
BEST_REACH = 3.0           # "Best on Kalshi" looks this far from the market line, the range tested
MAX_EDGE = 8.0             # a bigger edge, in points of win chance, is a stale or wrong price
ERROR_POINTS = 4.0         # the page's bar: about where a gap over Kalshi's price should start to pay (README)
LADDER_REACH = 14.0        # points either side of the market line: enough for an 80% cover on both sides
LEVELS = (0.6, 0.7, 0.8)   # how sure a reader can ask to be
RANGES = ((1, 6), (7, 14), (15, 99))    # Kalshi's winning margins, for either team
CALIBRATION_MOVES = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
HISTORY_BANDS = ((0.5, 2.5), (3, 3), (3.5, 3.5), (4, 5.5), (6, 6.5), (7, 7), (7.5, 9.5), (10, 10), (10.5, 13.5), (14, 99))
HISTORY_LINES = np.arange(-6.5, 24.5)   # points the favourite lays; Kalshi spreads are half points
STALE_GAME = timedelta(days=3)
MAX_MARGIN = 80
MARGINS = np.arange(-MAX_MARGIN, MAX_MARGIN + 1)
DISCLAIMER = (
    "Research, not betting advice. It prices a spread; it does not claim to know "
    "better than the market."
)


# ---------------------------------------------------------------- prices
def decimal_odds(american) -> float | None:
    value = _finite(american)
    if value is None or abs(value) < 100:
        return None
    return 1 + (value / 100 if value > 0 else 100 / -value)


def break_even(american) -> float | None:
    """Win share needed at this price, pushes refunded."""
    dec = decimal_odds(american)
    return None if dec is None else 1 / dec


def fair_share(home_odds, away_odds) -> float:
    """Home side's share of decided bets implied by the two prices, cut removed."""
    home, away = break_even(home_odds), break_even(away_odds)
    return 0.5 if home is None or away is None else home / (home + away)


def expected_value(cover: float, miss: float, american) -> float | None:
    """Profit per unit staked."""
    dec = decimal_odds(american)
    return None if dec is None else cover * (dec - 1) - miss


# ---------------------------------------------------------------- distribution
def _curve_pmf(mu, width, tails):
    """Student t around `mu`, before key numbers. The larger `tails` (its degrees
    of freedom), the closer to a normal curve."""
    mu = np.asarray(mu, float)[..., None]
    return stdtr(tails, (MARGINS + 0.5 - mu) / width) - stdtr(tails, (MARGINS - 0.5 - mu) / width)


def fit_key_numbers(lines, margins) -> dict:
    """The curve of results around the line, and each absolute margin's frequency
    relative to that curve. Width and tails are the ones that make the finished
    games likeliest, so both the middle and the ends count."""
    lines, margins = np.asarray(lines, float), np.asarray(margins, float)
    size = np.abs(MARGINS)
    values, at = np.unique(lines, return_inverse=True)
    counts = np.zeros((len(values), len(MARGINS)))
    np.add.at(counts, (at, np.clip(margins.astype(int), -MAX_MARGIN, MAX_MARGIN) + MAX_MARGIN), 1)
    observed = np.bincount(size, weights=counts.sum(0))

    def factor(curve):
        expected = np.bincount(size, weights=counts.sum(1) @ curve)
        return (observed + PSEUDO_GAMES) / (expected + PSEUDO_GAMES)

    def misfit(x):
        curve = _curve_pmf(values, x[0], 1 / x[1])
        p = curve * factor(curve)[size]
        return -(counts * np.log(np.maximum(p / p.sum(1, keepdims=True), 1e-12))).sum() / len(lines)

    width, inverse = minimize(misfit, [12.0, 0.06], method="Nelder-Mead", bounds=[(6, 20), (0.002, 0.25)],
                              options={"xatol": 1e-3, "fatol": 1e-7}).x
    return {"width": float(width), "tails": float(1 / inverse), "games": int(len(lines)),
            "factor": factor(_curve_pmf(values, width, 1 / inverse)), "share": observed / max(1, len(lines))}


def fit_history(history: pd.DataFrame) -> dict:
    """`fit_key_numbers` on the finished games since FIT_FROM."""
    recent = history[history["season"] >= FIT_FROM]
    return fit_key_numbers(recent["spread_line"], recent["margin"])


def margin_pmf(mu, fit) -> np.ndarray:
    p = _curve_pmf(mu, fit["width"], fit["tails"]) * fit["factor"][np.abs(MARGINS)]
    return p / p.sum(axis=-1, keepdims=True)


def chances(pmf, line):
    """(home covers, push, away covers) at `line`."""
    line = np.asarray(line, float)[..., None]
    return ((pmf * (MARGINS > line)).sum(-1), (pmf * (MARGINS == line)).sum(-1),
            (pmf * (MARGINS < line)).sum(-1))


def middle_half(pmf):
    """(low, high): the range from the 25th to the 75th percentile of margins.
    Margins are whole numbers, so it holds a little more than half."""
    total = np.asarray(pmf).cumsum(-1)
    return MARGINS[(total >= 0.25).argmax(-1)], MARGINS[(total >= 0.75).argmax(-1)]


def market_margin(line, share, fit) -> np.ndarray:
    """The margin at which `line` splits decided bets `share` : 1 - share."""
    games = np.stack(np.broadcast_arrays(np.atleast_1d(np.asarray(line, float)), np.asarray(share, float)))
    (line, share), at = np.unique(games, axis=1, return_inverse=True)    # solve each pair once
    low, high = line - 25.0, line + 25.0
    for _ in range(40):
        mid = (low + high) / 2
        home, _, away = chances(margin_pmf(mid, fit), line)
        short = home / (home + away) < share
        low, high = np.where(short, mid, low), np.where(short, high, mid)
    return ((low + high) / 2)[np.ravel(at)]


# ---------------------------------------------------------------- model weight
def earned_weight(composite: dict | None) -> dict:
    """Weight of a model margin beside the line: the slope of (result - line) on
    (model - line) over its held-out and walk-forward games. It counts only when
    the whole 99% interval is above zero."""
    x, y = [], []
    for g in list((composite or {}).get("outer_predictions", [])) + list((composite or {}).get("season_predictions", [])):
        line, result, wp = (_finite(g.get("spread_line")), _finite(g.get("result")), _finite(g.get(MARGIN_WP)))
        if None in (line, result, wp) or not g.get("ready", True):
            continue
        x.append(implied_margin(wp) - line)
        y.append(result - line)
    out = {"used": 0.0, "estimate": None, "low": None, "high": None, "games": len(x)}
    if len(x) < 100:
        return out
    x, y = np.array(x), np.array(y)
    slope = float(x @ y / (x @ x))
    se = float(np.sqrt(((y - slope * x) ** 2).sum() / (len(x) - 1) / (x @ x)))
    low, high = slope - WEIGHT_Z * se, slope + WEIGHT_Z * se
    out.update(estimate=round(slope, 3), low=round(low, 3), high=round(high, 3),
               used=round(min(slope, 1.0), 3) if low > 0 else 0.0)
    return out


# ---------------------------------------------------------------- history
def finished_games(schedule: pd.DataFrame) -> pd.DataFrame:
    """Regular season only: playoff games are priced, not counted as history."""
    games = schedule.copy()
    if "game_type" in games:
        games = games[games["game_type"].eq("REG")].copy()
    for column in ("home_spread_odds", "away_spread_odds"):
        if column not in games:
            games[column] = np.nan
    for column in ("spread_line", "home_score", "away_score"):
        games[column] = pd.to_numeric(games[column], errors="coerce")
    games["margin"] = games["home_score"] - games["away_score"]
    return games[games["season"].ge(FIRST_SEASON) & games["margin"].notna() & games["spread_line"].notna()]


def calibration(history: pd.DataFrame) -> dict | None:
    """Walk-forward check of step 2: price each season from earlier seasons only,
    at the closing line and at lines moved off it, and compare with results.
    Everything is from the favourite's side, because averaging both sides hides
    a bias; `move` is points added to what the favourite lays. `worst` is the
    largest miss for one size of spread at one move. `guide` checks what the page
    tells a reader: see `guide_check`."""
    parts, guide = [], []
    recent = history[history["season"] >= FIT_FROM]
    for season in sorted(s for s in recent["season"].unique() if s >= CALIBRATION_FROM):
        past, now = recent[recent["season"] < season], recent[recent["season"] == season]
        if len(past) < 500:
            continue
        fit = fit_history(past)
        line, margin = now["spread_line"].to_numpy(float), now["margin"].to_numpy(float)
        share = np.array([fair_share(h, a) for h, a in zip(now["home_spread_odds"], now["away_spread_odds"])])
        pmf = margin_pmf(market_margin(line, share, fit), fit)
        side = np.sign(line)
        size, won_by = np.abs(line), side * margin
        favoured = side != 0
        guide.append(guide_check(np.where(side[:, None] < 0, pmf[:, ::-1], pmf)[favoured], size[favoured], won_by[favoured]))
        for move in CALIBRATION_MOVES:
            home, push, away = chances(pmf, side * (size + move))
            parts.append(pd.DataFrame({"move": move, "size": size, "cover": np.where(side > 0, home, away), "push": push,
                                       "won": won_by > size + move, "tied": won_by == size + move})[side != 0])
    if not parts:
        return None
    rows = pd.concat(parts)
    table = [{"move": float(move), "games": int(len(r)),
              "cover_predicted": round(float(r["cover"].mean()), 4), "cover_actual": round(float(r["won"].mean()), 4),
              "push_predicted": round(float(r["push"].mean()), 4), "push_actual": round(float(r["tied"].mean()), 4)}
             for move, r in rows.groupby("move")]
    rows["band"] = pd.cut(rows["size"], [0, 2.5, 4, 6.5, 9.5, 99], labels=["2.5 or less", "3 to 4", "4.5 to 6.5", "7 to 9.5", "10 or more"])
    cells = rows.groupby(["band", "move"], observed=True).agg(cover=("cover", "mean"), won=("won", "mean"), games=("won", "size"))
    miss = (cells["cover"] - cells["won"])
    band, move = miss.abs().idxmax()
    checks = pd.concat(guide).groupby("check", sort=False).agg(
        said=("said", "mean"), happened=("happened", "mean"), count=("said", "size"))
    return {"first_season": CALIBRATION_FROM, "rows": table,
            "worst": {"spreads": str(band), "move": float(move), "miss": round(100 * float(miss[(band, move)]), 1),
                      "games": int(cells.loc[(band, move), "games"])},
            "guide": {"games": int(checks.loc["middle half", "count"]),
                      "checks": {name: {"said": round(float(c["said"]), 4), "happened": round(float(c["happened"]), 4)}
                                 for name, c in checks.iterrows()}}}


def guide_check(pmf, size, won_by) -> pd.DataFrame:
    """Said against happened for what the page tells a reader, on finished games
    from the favourite's side: every half point within LADDER_REACH that one side
    had a 60-70%, 70-80% or 80-90% chance to cover, the likeliest of Kalshi's
    winning margins, and the middle half of margins."""
    out = []
    for move in np.arange(-LADDER_REACH, LADDER_REACH + 1):
        at = np.floor(size + move) + 0.5
        cover, _, miss = chances(pmf, at)
        likelier = np.maximum(cover, miss)
        won = np.where(cover >= miss, won_by > at, won_by < at)
        for level in LEVELS:
            inside = (likelier >= level) & (likelier < level + 0.1)
            out.append(pd.DataFrame({"check": f"{level:.0%}", "said": likelier[inside], "happened": won[inside]}))
    rows = np.arange(len(size))
    ranges = [(low, high) for low, high in RANGES] + [(-high, -low) for low, high in RANGES]
    each = np.stack([(pmf * ((MARGINS >= low) & (MARGINS <= high))).sum(-1) for low, high in ranges], axis=1)
    landed = np.stack([(won_by >= low) & (won_by <= high) for low, high in ranges], axis=1)
    top = each.argmax(1)
    out.append(pd.DataFrame({"check": "likeliest margin", "said": each[rows, top], "happened": landed[rows, top]}))
    low, high = middle_half(pmf)
    inside = (MARGINS >= low[:, None]) & (MARGINS <= high[:, None])
    out.append(pd.DataFrame({"check": "middle half", "said": (pmf * inside).sum(-1), "happened": (won_by >= low) & (won_by <= high)}))
    return pd.concat(out)


# ---------------------------------------------------------------- one game
def price_game(line, home_odds, away_odds, fit, weight=0.0, model=None) -> dict:
    """Price one game at its market line, and at every half point around it."""
    listed = decimal_odds(home_odds) is not None and decimal_odds(away_odds) is not None
    if not listed:
        home_odds = away_odds = DEFAULT_ODDS
    market = float(market_margin(line, fair_share(home_odds, away_odds), fit)[0])
    margin = market + weight * (model - market) if weight and model is not None else market
    pmf = margin_pmf(margin, fit)
    home, push, away = (float(v) for v in chances(pmf, line))
    ev = {"home": expected_value(home, away, home_odds), "away": expected_value(away, home, away_odds)}
    best = max(ev, key=ev.get)
    steps = np.arange(-LADDER_REACH, LADDER_REACH + 0.25, 0.5) + line
    ladder = [[float(at)] + [round(float(v), 4) for v in chances(pmf, at)] for at in steps]
    low, high = middle_half(pmf)
    return {
        "line": float(line), "home_odds": int(home_odds), "away_odds": int(away_odds),
        "odds_listed": listed, "market_margin": round(market, 2), "margin": round(margin, 2),
        "home_cover": round(home, 4), "push": round(push, 4), "away_cover": round(away, 4),
        "home_ev": round(ev["home"], 4), "away_ev": round(ev["away"], 4),
        "pick": best if ev[best] > 0 else None, "middle": [int(low), int(high)], "ladder": ladder,
    }


def cover_history(history: pd.DataFrame) -> list[dict]:
    """How often favourites of each size covered each half-point line. Raw
    counts, shown beside the priced chance rather than used for it."""
    games = history[history["spread_line"] != 0]
    size = games["spread_line"].abs().to_numpy()
    won_by = (np.sign(games["spread_line"]) * games["margin"]).to_numpy()
    out = []
    for low, high in HISTORY_BANDS:
        band = won_by[(size >= low) & (size <= high)]
        if len(band):
            out.append({"from": low, "to": high, "games": len(band),
                        "covers": [[float(line), round(float((band > line).mean()), 4)] for line in HISTORY_LINES]})
    return out


def _same_line(history: pd.DataFrame, line: float):
    games = history[history["spread_line"].abs() == abs(line)]
    return games, (games["margin"] * np.where(games["spread_line"] >= 0, 1, -1)).to_numpy()


def margin_history(history: pd.DataFrame, line: float, ranges: list[dict]) -> list[dict]:
    """Kalshi's winning-margin ranges, each with how many past games at this
    closing line landed in it. Pooled as in `same_line_history`."""
    _, won_by = _same_line(history, line)
    favourite = "home" if line >= 0 else "away"
    out = []
    for r in ranges:
        team = won_by if r["side"] == favourite else -won_by
        top = np.inf if r["to"] is None else r["to"]
        out.append(dict(r, past=int(((team >= r["from"]) & (team <= top)).sum())))
    return out


def range_chances(margin: float, fit: dict, ranges: list[dict]) -> list[dict]:
    """The same ranges with this page's chance of each, from the spreads' curve."""
    pmf, out = margin_pmf(margin, fit), []
    for r in ranges:
        won_by = MARGINS if r["side"] == "home" else -MARGINS
        top = np.inf if r["to"] is None else r["to"]
        out.append(dict(r, chance=round(float(pmf[(won_by >= r["from"]) & (won_by <= top)].sum()), 4)))
    return out


def same_line_history(history: pd.DataFrame, line: float) -> dict:
    """Past games at exactly this closing line: how many there were, and in how
    many the favourite covered each half point. Home and away favourites are
    pooled, since the line already prices the venue and splitting them
    predicted worse. In a pick'em the home team stands in for the favourite."""
    games, won_by = _same_line(history, line)
    start = np.floor(abs(line)) + 0.5
    return {"games": len(games), "covered": [[float(at), int((won_by > at).sum())] for at in np.arange(start - 8, start + 8)]}


def best_kalshi(row: dict) -> dict | None:
    """The Kalshi price with the largest edge for one game: win chance minus the
    break-even chance after the fee. It is the best one there is, so it can be
    negative, and picking the best of about ten prices favours our own errors."""
    ladder = {line: (home, away) for line, home, _, away in row.get("ladder", [])}
    best = None
    for line, home_price, away_price in row.get("kalshi") or []:
        if abs(line - row["line"]) > BEST_REACH or line not in ladder:
            continue
        for side, price, chance in (("home", home_price, ladder[line][0]), ("away", away_price, ladder[line][1])):
            if price is None:
                continue
            edge = 100 * (chance - kalshi.cost(price))
            if abs(edge) <= MAX_EDGE and (best is None or edge > best["edge"]):
                best = {"side": side, "line": line, "price": price, "chance": chance, "edge": edge}
    return None if best is None else dict(best, edge=round(best["edge"], 1))


def current_week(schedule: pd.DataFrame, now) -> tuple[int, int] | None:
    """The earliest week with a game still to finish. A game without a score
    days after its kickoff (cancelled) does not hold the page back."""
    waiting = []
    for g in schedule.itertuples(index=False):
        kickoff = kickoff_utc(g.gameday, g.gametime)
        if kickoff is None or (_finite(g.home_score) is not None and _finite(g.away_score) is not None):
            continue
        if kickoff > now - STALE_GAME:
            waiting.append((int(g.season), int(g.week)))
    return min(waiting) if waiting else None


# ---------------------------------------------------------------- payload
def _ledger_row(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("locked", "ladder", "kalshi", "same_line", "margins", "result", "home_margin")}


def retired_rows(previous: dict | None, ledger, now) -> list[dict]:
    """Picks of the retired composite that kicked off but were never logged,
    whatever week they belong to."""
    logged = {str(r["game_id"]) for r in ledger}
    return [{k: v for k, v in r.items() if k not in ("locked", "result", "home_margin")}
            for r in (previous or {}).get("games", [])
            if r.get("model") == RETIRED_MODEL and r.get("model_side_sign")
            and pd.Timestamp(r["kickoff_utc"]) <= now and str(r["game_id"]) not in logged]


def build_payload(schedule, composite=None, previous=None, ledger=(), retired=(), now=None, snapshot_id=None,
                  kalshi_markets=None, team_wp=None):
    """Return (payload, new ledger rows).

    A row freezes at the last publish before its kickoff. Every frozen row not
    yet in the ledger is logged, including one from a week the page has already
    left, and a game first seen after kickoff never gets a row. `team_wp` is
    context only; without it, a game keeps the figures it last had.
    """
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    ledger = list(ledger)
    history = finished_games(schedule)
    fit = fit_history(history)
    weight = earned_weight(composite)
    models = {str(g["game_id"]): _finite(g.get(MARGIN_WP)) for g in (composite or {}).get("board", [])
              if g.get("ready", True)}

    rows = {r["game_id"]: dict(r, locked=True) for r in (previous or {}).get("games", [])
            if r.get("model") == MODEL_NAME and pd.Timestamp(r["kickoff_utc"]) <= now}
    shown_wp = {r["game_id"]: r.get("recent_wp") for r in (previous or {}).get("games", [])}
    logged = {r["game_id"] for r in ledger}
    new_rows = [_ledger_row(r) for r in rows.values() if r["game_id"] not in logged and r.get("line") is not None]

    week = current_week(schedule, now)
    team_ats = team_form.recent_ats(history, week[0]) if week else {}
    games = schedule[schedule["season"].eq(week[0]) & schedule["week"].eq(week[1])] if week else schedule.iloc[:0]
    for g in games.to_dict("records"):
        game_id, kickoff = str(g["game_id"]), kickoff_utc(g.get("gameday"), g.get("gametime"))
        if game_id in rows or kickoff is None or kickoff <= now:
            continue
        row = {"game_id": game_id, "nflverse_game_id": game_id, "model": MODEL_NAME, "fit_from": FIT_FROM,
               "curve": "student t", "season": int(g["season"]), "week": int(g["week"]), "kickoff_utc": kickoff.isoformat(),
               "home": g["home_team"], "away": g["away_team"], "line": None, "pick": None,
               "captured_utc": now.isoformat(), "snapshot_id": snapshot_id, "locked": False}
        row["recent_wp"] = ({"home": team_wp.get(row["home"]), "away": team_wp.get(row["away"])}
                            if team_wp else shown_wp.get(game_id))
        row["recent_ats"] = {"home": team_ats.get(row["home"]), "away": team_ats.get(row["away"])}
        line = _finite(g.get("spread_line"))
        if line is not None:
            wp = models.get(game_id)
            row.update(price_game(line, g.get("home_spread_odds"), g.get("away_spread_odds"), fit,
                                  weight["used"], implied_margin(wp) if wp is not None else None))
            if kalshi_markets:
                row["kalshi"] = kalshi.spreads(kalshi_markets, row["home"], row["away"], kickoff)
                row["kalshi_best"] = best_kalshi(row)
                row["same_line"] = same_line_history(history, line)
                row["margins"] = range_chances(row["margin"], fit, margin_history(
                    history, line, kalshi.winning_margins(kalshi_markets, row["home"], row["away"], kickoff)))
        rows[game_id] = row

    current = sorted((r for r in rows.values() if week and (r["season"], r["week"]) == week),
                     key=lambda r: (r["kickoff_utc"], r["home"]))
    graded = _grade_ledger(
        [dict(r, model_side_sign={"home": 1, "away": -1}.get(r.get("pick"))) for r in ledger + new_rows], schedule)
    old = [r for r in _grade_ledger(retired, schedule) if r.get("result")]
    top = sorted(range(1, 22), key=lambda k: -fit["share"][k])[:8]
    payload = {
        "schema": SCHEMA, "snapshot_id": snapshot_id, "generated_utc": now.isoformat(),
        "season": week[0] if week else None, "week": week[1] if week else None,
        "disclaimer": DISCLAIMER,
        "method": {
            "model": MODEL_NAME, "width": round(fit["width"], 2), "tails": round(fit["tails"], 1),
            "games": fit["games"], "fit_from": FIT_FROM, "first_season": FIRST_SEASON,
            "weight": weight, "default_odds": DEFAULT_ODDS, "error_points": ERROR_POINTS,
            "key_numbers": [{"margin": k, "share": round(float(fit["share"][k]), 4)} for k in sorted(top)],
            "line_source": "nflverse schedules spread_line and spread odds; no capture time from source",
        },
        "kalshi_captured_utc": now.isoformat() if any(r.get("kalshi") for r in current if not r["locked"]) else None,
        "calibration": calibration(history),
        "cover_history": cover_history(history),
        "games": current,
        "pick_record": dict(record(r.get("result") for r in graded if r.get("result")),
                            games_priced=len(graded)),
        "retired_record": record(r["result"] for r in old),
    }
    json.dumps(payload, allow_nan=False)
    return payload, new_rows


def write_outputs(payload, new_rows, directory) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    append_ledger(directory / "pricing_ledger.jsonl", new_rows)
    (directory / "latest.json").write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    with (directory / "latest.csv").open("w", newline="") as handle:
        fields = ["kickoff_utc", "away", "home", "line", "away_odds", "home_odds", "margin", "away_cover",
                  "push", "home_cover", "away_ev", "home_ev", "pick", "locked"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["games"])


def publish(directory, schedule, composite=None, now=None, snapshot_id=None, kalshi_markets=None,
            team_wp=None) -> tuple[dict, int]:
    """Rebuild the page's files in `directory` from what it last published."""
    directory = Path(directory)
    path = directory / "latest.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    stamp = pd.Timestamp(now or datetime.now(timezone.utc))
    retired = read_ledger(directory / "ledger.jsonl") + read_ledger(directory / "ledger_recovered.jsonl")
    late = retired_rows(previous, retired, stamp)
    payload, new_rows = build_payload(
        schedule, composite, previous, read_ledger(directory / "pricing_ledger.jsonl"),
        retired + late, stamp, snapshot_id, kalshi_markets, team_wp)
    append_ledger(directory / "ledger.jsonl", late)
    write_outputs(payload, new_rows, directory)
    return payload, len(new_rows)
