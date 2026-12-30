"""Kalshi's NFL spread prices for the spread pricing page.

Kalshi's public market list needs no key. Each market asks "TEAM wins by over
S points?" with S a half point: Yes is TEAM -S and No is the opponent +S, so
one market prices both sides of one spread. Prices are what it costs to buy
now (the asks), before Kalshi's fee.

Kalshi refuses requests made by other websites' pages, so the browser cannot
load these live; they are saved at each build with their capture time.
Any failure leaves the page without Kalshi prices.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

# ------------------------------------------------------------------ settings
URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
SERIES = "KXNFLSPREAD"
PAGE_SIZE = 1000
MAX_PAGES = 5
TEAM_ALIASES = {"JAC": "JAX", "LA": "LAR", "WSH": "WAS"}
FEE = 0.07                 # standard taker fee: FEE * p * (1 - p) per contract
EVENT = re.compile(rf"^{SERIES}-(\d{{2}}[A-Z]{{3}}\d{{2}})([A-Z]+)$")


def fetch_markets(timeout: float = 20, attempts: int = 3) -> list[dict]:
    markets, cursor = [], ""
    for _ in range(MAX_PAGES):
        query = {"series_ticker": SERIES, "status": "open", "limit": PAGE_SIZE}
        if cursor:
            query["cursor"] = cursor
        for attempt in range(1, attempts + 1):
            try:
                request = Request(f"{URL}?{urlencode(query)}", headers={"User-Agent": "nfl-top25-rankings/1.0"})
                with urlopen(request, timeout=timeout) as response:
                    page = json.load(response)
                break
            except (OSError, ValueError):
                if attempt == attempts:
                    raise
                time.sleep(3 * attempt)
        markets += page.get("markets") or []
        cursor = page.get("cursor") or ""
        if not cursor:
            break
    return markets


def cost(price: float) -> float:
    """What a $1 contract costs with the taker fee, before Kalshi rounds the
    order's fee up. Also the win chance needed to break even."""
    return price + FEE * price * (1 - price)


def _price(value) -> float | None:
    """A price someone is offering; 0 and 1 mean nobody is."""
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return round(price, 4) if 0 < price < 1 else None


def _team(code: str) -> str:
    return TEAM_ALIASES.get(code, code)


def spreads(markets, home: str, away: str, kickoff) -> list[list]:
    """[home line, home price, away price] for one game, home line positive when
    the home team is favoured. A price is None when nobody is offering it."""
    out = []
    for market in markets:
        event = EVENT.match(str(market.get("event_ticker", "")))
        strike = market.get("floor_strike")
        if not event or market.get("strike_type") != "greater" or not isinstance(strike, (int, float)):
            continue
        day = datetime.strptime(event[1].title(), "%y%b%d").replace(tzinfo=timezone.utc)
        if abs(day - kickoff) > timedelta(days=2):
            continue
        teams = {_team(event[2][:i]) + "@" + _team(event[2][i:]) for i in (2, 3)}
        if f"{away}@{home}" not in teams or strike % 1 != 0.5:
            continue
        team = _team(re.sub(r"\d+$", "", str(market.get("ticker", "")).rsplit("-", 1)[-1]))
        yes, no = _price(market.get("yes_ask_dollars")), _price(market.get("no_ask_dollars"))
        if yes is None and no is None:
            continue
        if team == home:
            out.append([float(strike), yes, no])
        elif team == away:
            out.append([-float(strike), no, yes])
    return sorted(out, key=lambda row: row[0])
