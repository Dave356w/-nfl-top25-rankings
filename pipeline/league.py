"""Project a Yahoo league's week: every matchup, the best lineups, and waiver adds.

Inputs are the flattened league from `pipeline.yahoo_league.fetch_league` and the
exact projection frame and Sleeper context the lineup page was built from, so a
player shows the same mean here as on every other page (rescaled only when the
league scores receptions differently from half-PPR).

What it answers:

* every matchup's projected score twice -- the lineup each manager has *set*
  in Yahoo, and the best lineup their roster allows -- with a win probability;
* for my team, which start/sit moves raise the projection;
* which available players (free agents and waivers) would raise my best
  lineup's projection this week, and whom to drop for them.

Once a game kicks off, a player's Yahoo points so far replace the projection in
proportion to how much of his game has been played.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import lineup_optimizer as lo

# Yahoo roster slot -> the positions that may fill it.
FLEX_SLOTS = {
    "W/R/T": ("WR", "RB", "TE"),
    "W/R": ("WR", "RB"),
    "W/T": ("WR", "TE"),
    "R/T": ("RB", "TE"),
    "Q/W/R/T": ("QB", "WR", "RB", "TE"),
    "OP": ("QB", "WR", "RB", "TE"),
}
POSITION_SLOTS = ("QB", "RB", "WR", "TE", "K", "DEF")
BENCH = frozenset({"BN", "IR", "IR+", "NA"})
GAME_HOURS = 3.25          # a game's length, for pro-rating a live projection
HALF_PPR = 0.5             # what the shared projection scores a reception
MIN_GAIN = 0.25            # an add or a swap must beat this many points to be listed
MAX_ADDS = 15


# ------------------------------------------------------------------ slots
def slot_rules(roster_positions: list[dict]) -> list[tuple[str, tuple[str, ...]]]:
    """One (slot, eligible positions) pair per starting seat, flex last.

    Flex seats go narrowest first (W/R before W/R/T before superflex): with
    nested eligibility, filling the fixed seats and then the narrowest flex
    with the best player left is optimal.
    """
    fixed, flex, skipped = [], [], []
    for entry in roster_positions or []:
        name, count = entry["position"], int(entry.get("count") or 0)
        if name in BENCH:
            continue
        if name in POSITION_SLOTS:
            fixed += [(name, (name,))] * count
        elif name in FLEX_SLOTS:
            flex += [(name, FLEX_SLOTS[name])] * count
        else:
            skipped.append(name)  # IDP and other slots this pipeline does not project
    flex.sort(key=lambda seat: len(seat[1]))
    return fixed + flex


def best_lineup(players: list[dict], rules, value: str = "mean") -> tuple[list[tuple[str, dict]], float]:
    """Greedy optimal lineup over `rules`.

    A player with ``locked`` set has had his game kick off: Yahoo no longer
    lets him move. A locked starter keeps his seat; a locked bench player
    cannot be started.
    """
    open_rules = list(rules)
    seated: list[tuple[str, dict]] = []
    used = set()
    for player in players:
        if not player.get("locked") or player.get("selected") in BENCH or not player.get("selected"):
            continue
        for i, (slot, _eligible) in enumerate(open_rules):
            if slot == player["selected"]:
                seated.append((slot, player))
                used.add(id(player))
                open_rules.pop(i)
                break
    pool = [p for p in players if id(p) not in used and not p.get("locked")]
    pool.sort(key=lambda p: (-(p.get(value) or 0.0), p.get("name") or ""))
    for slot, eligible in open_rules:
        for player in pool:
            if id(player) not in used and player.get("position") in eligible:
                seated.append((slot, player))
                used.add(id(player))
                break
    total = sum(p.get(value) or 0.0 for _slot, p in seated)
    return seated, round(total, 2)


def set_lineup(players: list[dict]) -> list[tuple[str, dict]]:
    return [(p["selected"], p) for p in players
            if p.get("selected") and p["selected"] not in BENCH]


def lineup_stats(seated: list[tuple[str, dict]]) -> dict:
    mean = sum(p.get("mean") or 0.0 for _s, p in seated)
    variance = sum((p.get("sd") or 0.0) ** 2 for _s, p in seated)
    return {"mean": round(mean, 2), "sd": round(math.sqrt(variance), 2)}


def win_probability(a: dict, b: dict) -> float | None:
    """P(team a outscores team b) under independent normal totals."""
    spread = math.sqrt((a.get("sd") or 0.0) ** 2 + (b.get("sd") or 0.0) ** 2)
    diff = (a.get("mean") or 0.0) - (b.get("mean") or 0.0)
    if spread <= 0:
        return 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
    return round(0.5 * (1 + math.erf(diff / (spread * math.sqrt(2)))), 4)


# ------------------------------------------------------------- projections
def _reference_lookup(ctx: dict) -> tuple[dict, dict]:
    """Sleeper reference rows by Yahoo id, and by (name key, team)."""
    ref = ctx.get("reference")
    by_id, by_key = {}, {}
    if ref is None or not len(ref):
        return by_id, by_key
    for _, row in ref.iterrows():
        yahoo_id = row.get("Yahoo ID")
        if yahoo_id is not None and pd.notna(yahoo_id):
            by_id[str(int(yahoo_id))] = row
        by_key.setdefault((row.get("Key"), row.get("Position")), row)
    return by_id, by_key


def project_players(players: list[dict], yahoo: pd.DataFrame, ctx: dict,
                    reception_points: float | None = None,
                    points: dict | None = None, now=None) -> dict[str, dict]:
    """Resolve each Yahoo league player to this run's projection, by player key."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    by_id, by_key = _reference_lookup(ctx)
    unique = {}
    for player in players:
        unique.setdefault(player["player_key"], player)
    entries = []
    for key, player in unique.items():
        ref = by_id.get(player.get("player_id"))
        name = ref["Sleeper_Name"] if ref is not None and player["position"] != "DEF" else player["name"]
        entries.append({"Name": str(name or ""), "Position": player["position"] or "WR",
                        "_player_key": key})
    if not entries:
        return {}
    roster = lo.build_roster(entries, yahoo, ctx)
    reception_delta = (reception_points - HALF_PPR) if reception_points is not None else 0.0
    out = {}
    for _, row in roster.iterrows():
        key = row["_player_key"]
        if key in out:
            continue
        player = unique[key]
        mean = float(row.get("FP") or 0.0)
        cv = row.get("Projection_CV")
        sd = float(cv) * mean if cv is not None and pd.notna(cv) else 0.0
        floor = row.get("Floor_P25")
        ceiling = row.get("Ceiling_P90")
        rec = None
        ref = by_id.get(player.get("player_id"))
        if ref is None:
            ref = by_key.get((row.get("Key"), row.get("Position")))
        if ref is not None:
            rec = pd.to_numeric(ref.get("Sleeper_Rec"), errors="coerce")
            rec = float(rec) if pd.notna(rec) else None
        if reception_delta and rec and mean > 0:
            scaled = max(0.0, mean + reception_delta * rec)
            ratio = scaled / mean
            mean, sd = scaled, sd * ratio
            floor = floor * ratio if pd.notna(floor) else floor
            ceiling = ceiling * ratio if pd.notna(ceiling) else ceiling
        kickoff = row.get("Game_Time")
        kickoff = pd.Timestamp(kickoff) if kickoff is not None and pd.notna(kickoff) else None
        if kickoff is not None:
            kickoff = kickoff.tz_localize("UTC") if kickoff.tzinfo is None else kickoff.tz_convert("UTC")
        pregame_mean = mean
        actual = (points or {}).get(key)
        state = "pregame"
        if kickoff is not None and kickoff <= now:
            played = min(1.0, (now - kickoff).total_seconds() / 3600 / GAME_HOURS)
            state = "final" if played >= 1.0 else "live"
            left = 1.0 - played
            mean = (actual or 0.0) + pregame_mean * left
            sd = sd * math.sqrt(left)
        unavailable = row.get("Unavailable_Reason")
        out[key] = {
            "mean": round(mean, 2),
            "pregame_mean": round(pregame_mean, 2),
            "sd": round(sd, 2),
            "floor": round(float(floor), 2) if floor is not None and pd.notna(floor) else None,
            "ceiling": round(float(ceiling), 2) if ceiling is not None and pd.notna(ceiling) else None,
            "actual": actual,
            "state": state,
            "locked": state != "pregame",
            "kickoff_utc": kickoff.strftime("%Y-%m-%d %H:%M") if kickoff is not None else None,
            "opponent": row.get("Opponent") if isinstance(row.get("Opponent"), str) else None,
            "injury": row.get("report_status") if isinstance(row.get("report_status"), str) else None,
            "unavailable": unavailable if isinstance(unavailable, str) and state == "pregame" else None,
            "source": row.get("Projection_Source"),
            "receptions": round(rec, 1) if rec else None,
        }
    return out


def _attach(players: list[dict], projections: dict) -> list[dict]:
    rows = []
    for player in players:
        row = dict(player)
        row.update(projections.get(player["player_key"], {
            "mean": 0.0, "pregame_mean": 0.0, "sd": 0.0, "locked": False,
            "state": "pregame", "unavailable": "not projected this week"}))
        if player.get("status") in {"IR", "O", "SUSP", "PUP-R", "NFI-R"} and row["state"] == "pregame":
            row["unavailable"] = row.get("unavailable") or f"Yahoo status {player['status']}"
        rows.append(row)
    return rows


# ------------------------------------------------------------- suggestions
def lineup_changes(players: list[dict], rules) -> list[dict]:
    """Start/sit moves from the set lineup to the best one, largest gain first."""
    current = set_lineup(players)
    best, _total = best_lineup(players, rules)
    current_ids = {id(p) for _s, p in current}
    best_ids = {id(p) for _s, p in best}
    start = sorted((p for _s, p in best if id(p) not in current_ids),
                   key=lambda p: -(p.get("mean") or 0))
    sit = sorted((p for _s, p in current if id(p) not in best_ids),
                 key=lambda p: (p.get("mean") or 0))
    moves = []
    for i, player in enumerate(start):
        bench = sit[i] if i < len(sit) else None
        gain = (player.get("mean") or 0) - ((bench or {}).get("mean") or 0)
        moves.append({"start": _brief(player), "bench": _brief(bench) if bench else None,
                      "gain": round(gain, 2)})
    return [m for m in moves if m["gain"] >= MIN_GAIN or m["bench"] is None]


def waiver_adds(roster: list[dict], available: list[dict], rules,
                limit: int = MAX_ADDS) -> list[dict]:
    """Available players who raise my best lineup this week, and whom to drop.

    The drop is the roster player whose loss costs the new lineup least; ties
    go to the least-owned player across Yahoo, a rough stand-in for
    rest-of-season value that a one-week projection cannot see.
    """
    _seated, base = best_lineup(roster, rules)
    droppable = [p for p in roster if not (p.get("locked") and p.get("selected") not in BENCH)]
    adds = []
    for candidate in available:
        if candidate.get("locked") or (candidate.get("mean") or 0) <= 0:
            continue
        best = None
        for drop in droppable:
            trial = [p for p in roster if p is not drop] + [candidate]
            _s, total = best_lineup(trial, rules)
            gain = total - base
            # Equal gains: drop the least-rostered player, then the lower projection.
            rank = (round(gain, 2), -(drop.get("percent_owned") or 0.0),
                    -(drop.get("pregame_mean") or 0.0))
            if best is None or rank > best[0]:
                best = (rank, drop, gain)
        if best is None or best[2] < MIN_GAIN:
            continue
        _rank, drop, gain = best
        adds.append({
            "add": _brief(candidate),
            "drop": _brief(drop),
            "gain": round(gain, 2),
            "waivers": candidate.get("ownership_type") == "waivers",
            "waiver_date": candidate.get("waiver_date"),
            "drop_warning": _drop_warning(drop),
        })
    adds.sort(key=lambda a: (-a["gain"], a["add"]["name"] or ""))
    return adds[:limit]


def _drop_warning(player: dict) -> str | None:
    owned = player.get("percent_owned")
    if player.get("unavailable") and (owned or 0) >= 40:
        return (f"{player['name']} is out this week but {owned:.0f}% rostered -- "
                "check his value beyond this week before dropping")
    if (owned or 0) >= 60:
        return f"{player['name']} is {owned:.0f}% rostered -- a weekly projection ignores later weeks"
    return None


def _brief(player: dict | None) -> dict | None:
    if not player:
        return None
    keys = ("player_key", "name", "position", "team", "opponent", "selected", "mean",
            "pregame_mean", "floor", "ceiling", "actual", "state", "injury", "unavailable",
            "percent_owned", "ownership_type", "waiver_date", "status", "receptions")
    return {k: player.get(k) for k in keys if k in player}


def _seats(seated: list[tuple[str, dict]]) -> list[dict]:
    return [dict(_brief(p), slot=slot) for slot, p in seated]


# --------------------------------------------------------------- payload
def build(league: dict, yahoo: pd.DataFrame, ctx: dict, now=None,
          generated_utc: str | None = None, snapshot_id: str | None = None) -> dict:
    settings = league["settings"]
    rules = slot_rules(settings.get("roster_positions") or [])
    if not rules:
        raise ValueError("League settings list no starting roster slots")
    reception = settings.get("reception_points")
    everyone = [p for players in league["rosters"].values() for p in players] + league["free_agents"]
    projections = project_players(everyone, yahoo, ctx, reception, league.get("points"), now)

    teams = {t["team_key"]: dict(t) for t in league["teams"]}
    rosters = {key: _attach(players, projections) for key, players in league["rosters"].items()}
    mine = next((key for key, team in teams.items() if team.get("mine")), None)

    summaries = {}
    for key, team in teams.items():
        roster = rosters.get(key, [])
        current = set_lineup(roster)
        best, _total = best_lineup(roster, rules)
        summaries[key] = {
            "team_key": key,
            "name": team.get("name"),
            "mine": key == mine,
            "set": lineup_stats(current),
            "best": lineup_stats(best),
            "set_lineup": _seats(current),
            "best_lineup": _seats(best),
            "bench": [_brief(p) for p in sorted(roster, key=lambda p: -(p.get("mean") or 0))
                      if id(p) not in {id(x) for _s, x in current}],
            "empty_slots": max(0, len(rules) - len(current)),
        }

    matchups = []
    for matchup in league["matchups"]:
        sides = []
        for team in matchup["teams"]:
            summary = dict(summaries.get(team["team_key"], {"team_key": team["team_key"],
                                                            "name": team.get("name")}))
            summary["yahoo_points"] = team.get("points")
            summary["yahoo_projected"] = team.get("yahoo_projected")
            summary["yahoo_win_probability"] = team.get("win_probability")
            sides.append(summary)
        if len(sides) == 2 and "set" in sides[0] and "set" in sides[1]:
            p = win_probability(sides[0]["set"], sides[1]["set"])
            sides[0]["win_probability"], sides[1]["win_probability"] = p, round(1 - p, 4)
            q = win_probability(sides[0]["best"], sides[1]["best"])
            sides[0]["win_probability_best"], sides[1]["win_probability_best"] = q, round(1 - q, 4)
        matchups.append({"status": matchup.get("status"), "is_playoffs": matchup.get("is_playoffs"),
                         "mine": any(s.get("team_key") == mine for s in sides), "teams": sides})
    matchups.sort(key=lambda m: not m["mine"])

    available = _attach(league["free_agents"], projections)
    suggestions = {"lineup": [], "adds": []}
    if mine:
        suggestions["lineup"] = lineup_changes(rosters[mine], rules)
        suggestions["adds"] = waiver_adds(rosters[mine], available, rules)

    top_available = {}
    for position in POSITION_SLOTS:
        rows = [p for p in available if p.get("position") == position and (p.get("mean") or 0) > 0]
        rows.sort(key=lambda p: -(p.get("mean") or 0))
        top_available[position] = [_brief(p) for p in rows[:10]]

    projected = sum(1 for p in everyone if (projections.get(p["player_key"]) or {}).get("pregame_mean"))
    notes = []
    if reception is not None and abs(reception - HALF_PPR) > 1e-9:
        notes.append(f"League scores {reception:g} per reception; half-PPR projections "
                     "rescaled with Sleeper's projected receptions.")
    elif reception is None:
        notes.append("Reception scoring not found in league settings; projections are half-PPR.")
    skipped = [e["position"] for e in settings.get("roster_positions") or []
               if e["position"] not in BENCH and e["position"] not in POSITION_SLOTS
               and e["position"] not in FLEX_SLOTS]
    if skipped:
        notes.append(f"Slots not projected: {', '.join(sorted(set(skipped)))}.")
    if not mine:
        notes.append("No team in this league is owned by the authorized Yahoo account.")
    return {
        "schema": 1,
        "status": "ok",
        "generated_utc": generated_utc,
        "snapshot_id": snapshot_id,
        "league": {
            "name": settings.get("name"),
            "season": settings.get("season"),
            "week": league["week"],
            "num_teams": settings.get("num_teams"),
            "reception_points": reception,
            "slots": [slot for slot, _e in rules],
        },
        "my_team_key": mine,
        "projection": ctx.get("projection_label"),
        "counts": {"players": len(everyone), "projected": projected,
                   "available": len(available), "yahoo_calls": league.get("calls")},
        "matchups": matchups,
        "suggestions": suggestions,
        "available": top_available,
        "notes": notes,
    }
