#!/usr/bin/env python3
"""Refresh only the spread pricing page (ats.html) with current Kalshi prices.

tools/kalshi_watch.sh runs this through a game day. It writes nothing if a feed
is down, so the last good page stays live. Rankings, lineup and Showdown files
are never touched.

    python run_kalshi.py            # refresh now
    python run_kalshi.py --wait     # print the seconds until the next refresh is
                                    # due; exit 3 if no game is near
                                    # (standard library only)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ------------------------------------------------------------------ settings
DIRECTORY = Path(__file__).resolve().parent / "site" / "data" / "ats"
WATCH = timedelta(hours=12)             # stay on watch while a game starts within this
BEFORE_KICKOFF = timedelta(hours=6)     # refresh from this long before the next kickoff
EVERY = timedelta(minutes=30)
LAST_CALL = timedelta(minutes=7)        # and once more this long before each kickoff
LAST_CALL_GAP = timedelta(minutes=10)   # unless prices are newer than this by then
NOTHING_NEAR = 3


def _time(value) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def next_refresh(payload: dict, now: datetime) -> datetime | None:
    """When to refresh next, or None if no remaining game needs it. A game
    locks the prices it has at kickoff, so each one gets a last call."""
    kickoffs = sorted(k for k in (_time(g["kickoff_utc"]) for g in payload.get("games", [])) if now < k <= now + WATCH)
    if not kickoffs:
        return None
    opens = max(now, kickoffs[0] - BEFORE_KICKOFF)
    if not payload.get("kalshi_captured_utc"):
        return opens
    captured = _time(payload["kalshi_captured_utc"])
    last_calls = [k - LAST_CALL for k in kickoffs if k - LAST_CALL >= captured + LAST_CALL_GAP]
    due = max(opens, min([captured + EVERY] + last_calls))
    return due if due < kickoffs[-1] else None


def refresh(directory: Path, now: datetime) -> bool:
    """True if new prices were written; False if a feed was unavailable."""
    from pipeline import ats_research, kalshi, spread_pricing

    previous = json.loads((directory / "latest.json").read_text())
    last = now.year if now.month >= 3 else now.year - 1
    try:
        markets = kalshi.fetch_markets()
        schedule = ats_research.load_schedule(range(spread_pricing.FIRST_SEASON, last + 1), playoffs=True)
    except (OSError, ValueError) as error:
        print(f"::warning::Kalshi refresh skipped, a feed is unavailable: {error}")
        return False
    if not markets:
        print("::warning::Kalshi refresh skipped, it listed no spread markets")
        return False
    try:
        composite = ats_research.load_composite()
    except (OSError, ValueError):       # only the model weight needs it
        composite = None
    payload, logged = spread_pricing.publish(directory, schedule, composite, now=now,
                                             snapshot_id=previous.get("snapshot_id"), kalshi_markets=markets)
    priced = sum(bool(g.get("kalshi")) and not g["locked"] for g in payload["games"])
    print(f"Kalshi prices refreshed for {priced} open game(s); {logged} newly locked row(s) logged.")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    if args.wait:
        due = next_refresh(json.loads((DIRECTORY / "latest.json").read_text()), now)
        if due is None:
            return NOTHING_NEAR
        print(math.ceil((due - now).total_seconds()))
        return 0
    refresh(DIRECTORY, now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
