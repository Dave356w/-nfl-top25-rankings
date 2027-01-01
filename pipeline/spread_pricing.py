"""Spread pricing page: what a point spread is worth at a given number and price.

This is research, not betting advice. Three steps per game:

1. Margin. The market's own margin: the value at which the nflverse line is
   fair at its own two prices with the bookmaker's cut removed. A model may move
   it, margin += w * (model - margin), but only with the weight w it has earned
   on finished games (see earned_weight); until then w is 0.
2. Key numbers. Final margins pile up on 3, 7, 6, 10 and 14. A normal curve
   around the margin is reweighted by how often each absolute margin occurred
   in finished games, giving cover, push and miss chances at any line.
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
from scipy.special import ndtr

from pipeline import kalshi, team_form
from pipeline.ats_research import (
    MARGIN_WP, MODEL_NAME as RETIRED_MODEL, _finite, _grade_ledger, append_ledger,
    grade, implied_margin, kickoff_utc, read_ledger, record,
)

# ---------------------------------------------------------------- config
SCHEMA = 3
MODEL_NAME = "Market margin + key numbers"
FIRST_SEASON = 2001        # first season of finished games used
CALIBRATION_FROM = 2006    # first season with spread prices
DEFAULT_ODDS = -110
PSEUDO_GAMES = 10.0        # shrinks each margin's key-number factor toward 1
WEIGHT_Z = 2.576           # 99% interval: the weight is looked at every week
BEST_REACH = 3.0           # "Best on Kalshi" looks this far from the market line, the range tested
MAX_EDGE = 8.0             # a bigger edge, in points of win chance, is a stale or wrong price
ERROR_POINTS = 4.0         # the largest miss of step 2 for favourites or underdogs in `calibration`
LADDER_REACH = 7.0         # points either side of the market line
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
def _normal_pmf(mu, sd):
    mu = np.asarray(mu, float)[..., None]
    return ndtr((MARGINS + 0.5 - mu) / sd) - ndtr((MARGINS - 0.5 - mu) / sd)


def fit_key_numbers(lines, margins) -> dict:
    """Spread of results around the line, and each absolute margin's frequency
    relative to a normal curve with that spread."""
    lines, margins = np.asarray(lines, float), np.asarray(margins, float)
    sd = float(np.sqrt(np.mean((margins - lines) ** 2)))
    values, counts = np.unique(lines, return_counts=True)
    expected = np.zeros(MAX_MARGIN + 1)
    np.add.at(expected, np.abs(MARGINS), counts @ _normal_pmf(values, sd))
    seen = np.clip(np.abs(margins).astype(int), 0, MAX_MARGIN)
    observed = np.bincount(seen, minlength=MAX_MARGIN + 1)
    return {"sd": sd, "games": int(len(lines)),
            "factor": (observed + PSEUDO_GAMES) / (expected + PSEUDO_GAMES),
            "share": observed / max(1, len(lines))}


def margin_pmf(mu, fit) -> np.ndarray:
    p = _normal_pmf(mu, fit["sd"]) * fit["factor"][np.abs(MARGINS)]
    return p / p.sum(axis=-1, keepdims=True)


def chances(pmf, line):
    """(home covers, push, away covers) at `line`."""
    line = np.asarray(line, float)[..., None]
    return ((pmf * (MARGINS > line)).sum(-1), (pmf * (MARGINS == line)).sum(-1),
            (pmf * (MARGINS < line)).sum(-1))


def market_margin(line, share, fit) -> np.ndarray:
    """The margin at which `line` splits decided bets `share` : 1 - share."""
    line, share = np.atleast_1d(np.asarray(line, float)), np.atleast_1d(np.asarray(share, float))
    low, high = line - 25.0, line + 25.0
    for _ in range(40):
        mid = (low + high) / 2
        home, _, away = chances(margin_pmf(mid, fit), line)
        short = home / (home + away) < share
        low, high = np.where(short, mid, low), np.where(short, high, mid)
    return (low + high) / 2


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
    games = schedule.copy()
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
    largest miss for one size of spread at one move."""
    parts = []
    for season in sorted(s for s in history["season"].unique() if s >= CALIBRATION_FROM):
        past, now = history[history["season"] < season], history[history["season"] == season]
        if len(past) < 500:
            continue
        fit = fit_key_numbers(past["spread_line"], past["margin"])
        line, margin = now["spread_line"].to_numpy(float), now["margin"].to_numpy(float)
        share = np.array([fair_share(h, a) for h, a in zip(now["home_spread_odds"], now["away_spread_odds"])])
        pmf = margin_pmf(market_margin(line, share, fit), fit)
        side = np.sign(line)
        size, won_by = np.abs(line), side * margin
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
    return {"first_season": CALIBRATION_FROM, "rows": table,
            "worst": {"spreads": str(band), "move": float(move), "miss": round(100 * float(miss[(band, move)]), 1),
                      "games": int(cells.loc[(band, move), "games"])}}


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
    return {
        "line": float(line), "home_odds": int(home_odds), "away_odds": int(away_odds),
        "odds_listed": listed, "market_margin": round(market, 2), "margin": round(margin, 2),
        "home_cover": round(home, 4), "push": round(push, 4), "away_cover": round(away, 4),
        "home_ev": round(ev["home"], 4), "away_ev": round(ev["away"], 4),
        "pick": best if ev[best] > 0 else None, "ladder": ladder,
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


def kalshi_record(rows) -> dict:
    """One contract on each graded game's best Kalshi price. Prices differ, so
    wins are read against `needed`, the wins that would have paid for them."""
    done = [r["kalshi_best"] for r in rows if (r.get("kalshi_best") or {}).get("result")]
    wins, needed = sum(b["result"] == "W" for b in done), sum(kalshi.cost(b["price"]) for b in done)
    return {"wins": wins, "losses": len(done) - wins, "needed": round(needed, 1),
            "return": round((wins - needed) / needed, 4) if done else None}


def grade_kalshi(rows, schedule) -> list[dict]:
    finals = {str(g.game_id): _finite(g.home_score) - _finite(g.away_score) for g in schedule.itertuples(index=False)
              if _finite(g.home_score) is not None and _finite(g.away_score) is not None}
    out = []
    for row in rows:
        best, margin = row.get("kalshi_best"), finals.get(str(row["game_id"]))
        if best:
            result = None if margin is None else grade(1 if best["side"] == "home" else -1, margin, best["line"])
            out.append({k: row[k] for k in ("game_id", "season", "week", "home", "away", "line")}
                       | {"home_margin": margin, "kalshi_best": dict(best, result=result)})
    return out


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
                  kalshi_markets=None, kalshi_replay=(), team_wp=None):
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
    fit = fit_key_numbers(history["spread_line"], history["margin"])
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
        row = {"game_id": game_id, "nflverse_game_id": game_id, "model": MODEL_NAME,
               "season": int(g["season"]), "week": int(g["week"]), "kickoff_utc": kickoff.isoformat(),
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
                row["margins"] = margin_history(
                    history, line, kalshi.winning_margins(kalshi_markets, row["home"], row["away"], kickoff))
        rows[game_id] = row

    current = sorted((r for r in rows.values() if week and (r["season"], r["week"]) == week),
                     key=lambda r: (r["kickoff_utc"], r["home"]))
    graded = _grade_ledger(
        [dict(r, model_side_sign={"home": 1, "away": -1}.get(r.get("pick"))) for r in ledger + new_rows], schedule)
    live, replay = grade_kalshi(ledger + new_rows, schedule), grade_kalshi(kalshi_replay, schedule)
    seen = {r["game_id"] for r in live}
    replay = [r for r in replay if r["game_id"] not in seen]
    old = [r for r in _grade_ledger(retired, schedule) if r.get("result")]
    top = sorted(range(1, 22), key=lambda k: -fit["share"][k])[:8]
    payload = {
        "schema": SCHEMA, "snapshot_id": snapshot_id, "generated_utc": now.isoformat(),
        "season": week[0] if week else None, "week": week[1] if week else None,
        "disclaimer": DISCLAIMER,
        "method": {
            "model": MODEL_NAME, "sd": round(fit["sd"], 2), "games": fit["games"], "first_season": FIRST_SEASON,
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
        "kalshi_record": kalshi_record(live),
        "kalshi_replay_record": kalshi_record(replay),
        "kalshi_results": [dict(r, source=source) for source, rows_ in (("live", live), ("replay", replay)) for r in rows_],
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
        retired + late, stamp, snapshot_id, kalshi_markets,
        read_ledger(directory / "kalshi_replay_2026.jsonl"), team_wp)
    append_ledger(directory / "ledger.jsonl", late)
    write_outputs(payload, new_rows, directory)
    return payload, len(new_rows)
