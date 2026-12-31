#!/usr/bin/env python3
"""Refresh only the spread pricing page (ats.html) with current Kalshi prices.

kalshi_refresh.yml runs this every 30 minutes. It does nothing unless a game
kicks off soon and the published prices have aged, and it writes nothing if a
feed is down, so the last good page stays live. Rankings, lineup and Showdown
files are never touched.

    python run_kalshi.py            # refresh if due
    python run_kalshi.py --check    # exit 0 if due, 3 if not (standard library only)
    python run_kalshi.py --force    # refresh now
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ------------------------------------------------------------------ settings
DIRECTORY = Path(__file__).resolve().parent / "site" / "data" / "ats"
BEFORE_KICKOFF = timedelta(hours=6)     # refresh while a game starts within this
MIN_AGE = timedelta(minutes=20)         # late scheduled runs can land together
NOT_DUE = 3


def _time(value) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def due(payload: dict, now: datetime) -> bool:
    soon = any(now < _time(g["kickoff_utc"]) <= now + BEFORE_KICKOFF for g in payload.get("games", []))
    captured = payload.get("kalshi_captured_utc")
    return soon and (captured is None or now - _time(captured) >= MIN_AGE)


def refresh(directory: Path, now: datetime) -> bool:
    """True if new prices were written; False if a feed was unavailable."""
    from pipeline import ats_research, kalshi, spread_pricing

    previous = json.loads((directory / "latest.json").read_text())
    last = now.year if now.month >= 3 else now.year - 1
    try:
        markets = kalshi.fetch_markets()
        schedule = ats_research.load_schedule(range(spread_pricing.FIRST_SEASON, last + 1))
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
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    path = DIRECTORY / "latest.json"
    ready = path.exists() and (args.force or due(json.loads(path.read_text()), now))
    if args.check:
        print("Refresh due." if ready else "No game starting soon, or prices are recent.")
        return 0 if ready else NOT_DUE
    if ready:
        refresh(DIRECTORY, now)
    return 0


if __name__ == "__main__":
    sys.exit(main())
