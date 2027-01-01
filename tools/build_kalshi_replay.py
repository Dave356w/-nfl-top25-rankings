#!/usr/bin/env python3
"""Replay "Best on Kalshi" for finished games from Kalshi's archived prices.

For each game: Kalshi's last hourly quote before kickoff, nflverse's closing
line, and key numbers fitted on earlier seasons only. Yes costs the ask and No
costs 1 - the Yes bid. Writes site/data/ats/kalshi_replay_2026.jsonl for
research; the page does not show it. Kalshi limits request rates, so the
prices are cached in kalshi_cache/ and a stopped run can be resumed.

    python tools/build_kalshi_replay.py --season 2026 --from-week 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import ats_research as ats, kalshi, spread_pricing as sp  # noqa: E402

API = "https://api.elections.kalshi.com/trade-api/v2/"
CACHE = ROOT / "kalshi_cache"
PAUSE = 2.5


def get(path: str, **query) -> dict:
    for attempt in range(8):
        try:
            request = Request(f"{API}{path}?{urlencode(query)}", headers={"User-Agent": "nfl-top25-rankings/1.0"})
            with urlopen(request, timeout=30) as response:
                time.sleep(PAUSE)
                return json.load(response)
        except HTTPError as error:
            if error.code != 429 or attempt == 7:
                raise
            time.sleep(4 * (attempt + 1))
    raise RuntimeError("unreachable")


def settled_markets() -> list[dict]:
    path = CACHE / "settled.json"
    if path.exists():
        return json.loads(path.read_text())
    markets, cursor = [], ""
    while True:
        page = get("markets", series_ticker=kalshi.SERIES, status="settled", limit=1000,
                   **({"cursor": cursor} if cursor else {}))
        markets += page["markets"]
        cursor = page.get("cursor") or ""
        if not cursor:
            break
    path.write_text(json.dumps(markets))
    return markets


def quotes(game_id: str, tickers: list[str], kickoff: int) -> dict[str, tuple]:
    """{ticker: (yes ask, yes bid)} at the last hourly quote before kickoff."""
    path = CACHE / f"{game_id}.json"
    if not path.exists():
        path.write_text(json.dumps(get("markets/candlesticks", market_tickers=",".join(tickers),
                                       start_ts=kickoff - 3 * 3600, end_ts=kickoff, period_interval=60)))
    out = {}
    for market in json.loads(path.read_text()).get("markets", []):
        candles = [c for c in market.get("candlesticks", []) if c["end_period_ts"] <= kickoff]
        if candles:
            out[market["market_ticker"]] = (candles[-1]["yes_ask"].get("close_dollars"),
                                            candles[-1]["yes_bid"].get("close_dollars"))
    return out


def record(rows, schedule) -> dict:
    """One contract on each finished game's best price. Prices differ, so wins
    are read against `needed`, the wins that would have paid for them."""
    finals = {str(g.game_id): g.home_score - g.away_score
              for g in schedule.dropna(subset=["home_score", "away_score"]).itertuples(index=False)}
    done = [(r["kalshi_best"], finals[r["game_id"]]) for r in rows if r.get("kalshi_best") and r["game_id"] in finals]
    wins = sum(sp.grade(1 if b["side"] == "home" else -1, margin, b["line"]) == "W" for b, margin in done)
    needed = sum(kalshi.cost(b["price"]) for b, _ in done)
    return {"wins": wins, "losses": len(done) - wins, "needed": round(needed, 1),
            "return": round((wins - needed) / needed, 4) if done else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--from-week", type=int, default=10)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)

    schedule = ats.load_schedule(range(sp.FIRST_SEASON, args.season + 1))
    games = sp.finished_games(schedule)
    past = games[games["season"] < args.season]
    fit = sp.fit_key_numbers(past["spread_line"], past["margin"])
    games = games[games["season"].eq(args.season) & games["week"].ge(args.from_week)]
    markets, rows, missing = settled_markets(), [], []
    for g in games.to_dict("records"):
        kickoff = ats.kickoff_utc(g["gameday"], g["gametime"])
        line = float(g["spread_line"])
        # Any price will do here: spreads() is only used to match the game and read its home line.
        listed = [(m, kalshi.spreads([dict(m, yes_ask_dollars="0.5")], g["home_team"], g["away_team"], kickoff))
                  for m in markets]
        near = [m for m, found in listed if found and abs(found[0][0] - line) <= sp.BEST_REACH]
        quoted = quotes(g["game_id"], [m["ticker"] for m in near], int(kickoff.timestamp())) if near else {}
        priced = [dict(m, yes_ask_dollars=quoted[m["ticker"]][0],
                       no_ask_dollars=None if quoted[m["ticker"]][1] is None else 1 - float(quoted[m["ticker"]][1]))
                  for m in near if m["ticker"] in quoted]
        row = {"game_id": g["game_id"], "season": int(g["season"]), "week": int(g["week"]),
               "home": g["home_team"], "away": g["away_team"], "line": line}
        row |= sp.price_game(line, g["home_spread_odds"], g["away_spread_odds"], fit)
        row["kalshi"] = kalshi.spreads(priced, row["home"], row["away"], kickoff)
        best = sp.best_kalshi(row)
        if best is None:
            missing.append(g["game_id"])
            continue
        rows.append({k: row[k] for k in ("game_id", "season", "week", "home", "away", "line")}
                    | {"kickoff_utc": kickoff.isoformat(), "kalshi_best": best})
    out = ROOT / "site" / "data" / "ats" / f"kalshi_replay_{args.season}.jsonl"
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"{len(rows)} game(s) replayed to {out.relative_to(ROOT)}; no quotes for {missing or 'none'}")
    print(record(rows, schedule))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
