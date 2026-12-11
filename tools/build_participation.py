#!/usr/bin/env python3
"""Record whether each archived player took the field, for the range replay.

model/actual_results_2026.csv leaves out any player with no weekly stat row.
That row is missing both for a player who never played and for one who played
without a fantasy stat, and either way a Showdown entry that held him scored
zero for him. This file lets tools/grade_showdown_ranges.js tell those cases
apart instead of dropping them:

    game_id, player_key, nflverse_game_id, snaps, offense_snaps, roster_status

`snaps` counts offense plus special-teams snaps (0 when the player is absent
from nflverse snap counts, which list everyone with at least one snap).
`stat_fp` is the player's Yahoo score from his nflverse weekly stat row (blank
when he has none), which also covers players whose Yahoo ID the actuals file
could not bridge. `roster_status` is that week's nflverse roster status,
matched by ID, else by a unique name on that team's roster that week.
Unmatched players, team defenses and games whose snap counts are not
published yet are left out, so the grader keeps them missing.

    python tools/build_participation.py --output model/participation_2026.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.projection_archive import load_exclusions  # noqa: E402
from pipeline.showdown_archive_backtest import _team  # noqa: E402
from pipeline.showdown_backtest import yahoo_offensive_points  # noqa: E402
from tools.build_actuals import ARCHIVE, PLAYER_IDS_FALLBACK  # noqa: E402

RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
COLUMNS = ["game_id", "player_key", "nflverse_game_id", "snaps", "offense_snaps", "roster_status",
           "stat_fp"]


def sources(season):
    return {
        "snaps": f"{RELEASES}/snap_counts/snap_counts_{season}.csv",
        "rosters": f"{RELEASES}/weekly_rosters/roster_weekly_{season}.csv",
        "stats": f"{RELEASES}/stats_player/stats_player_week_{season}.csv",
        "ids": PLAYER_IDS_FALLBACK,
    }


def archived_players(archive=ARCHIVE, excluded=()):
    """{game_id: {"kickoff_utc", "players": {key: {pos, team, name}}}} from the archive."""
    import gzip
    import json
    excluded, games = set(excluded), {}
    for path in sorted((Path(archive) / "snapshots").glob("*.json.gz")):
        snapshot = json.loads(gzip.decompress(path.read_bytes()))
        if snapshot.get("snapshot_id") in excluded:
            continue
        for row in snapshot.get("predictions") or []:
            game = games.setdefault(str(row["game_id"]), {"players": {}})
            game.setdefault("kickoff_utc", row["kickoff_utc"])
            game["players"][row["player_key"]] = {"pos": row["position"], "team": row["team"],
                                                  "name": row.get("player", "")}
    return games


def _name(value):
    """Loose name key: lower case letters only, generational suffixes dropped."""
    import re
    words = re.sub(r"[^a-z ]", "", str(value).lower().replace("-", " ")).split()
    return " ".join(w for w in words if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _games_by_teams(snaps):
    """{frozenset(teams): [(week, nflverse game id), ...]} from snap-count game ids."""
    found = {}
    for game_id, week, team, opponent in snaps[["game_id", "week", "team", "opponent"]] \
            .drop_duplicates("game_id").itertuples(index=False):
        found.setdefault(frozenset((_team(team), _team(opponent))), []).append((int(week), game_id))
    return found


def build(games, snaps, rosters, ids, stats):
    """Return (participation frame, audit) for archived games with snap counts."""
    snaps, rosters, ids, stats = snaps.copy(), rosters.copy(), ids.copy(), stats.copy()
    stats["fp"] = yahoo_offensive_points(stats)
    stat_index = dict(zip(zip(stats["game_id"], stats["player_id"]), stats["fp"]))
    snaps["week"] = snaps["week"].astype(int)
    rosters["week"] = rosters["week"].astype(int)
    rosters["team"] = rosters["team"].map(_team)
    ids["yahoo_id"] = ids["yahoo_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    yahoo_to_gsis = dict(ids.dropna(subset=["yahoo_id", "gsis_id"])[["yahoo_id", "gsis_id"]]
                         .itertuples(index=False))
    for column in ("offense_snaps", "st_snaps"):
        snaps[column] = pd.to_numeric(snaps[column], errors="coerce").fillna(0)
    snap_index = {(g, p): (o, st) for g, p, o, st in
                  snaps[["game_id", "pfr_player_id", "offense_snaps", "st_snaps"]].itertuples(index=False)}
    roster_index = {(g, w, t): (s, pfr, g) for g, w, t, s, pfr in
                    rosters[["gsis_id", "week", "team", "status", "pfr_id"]].itertuples(index=False)}
    # Fallback for players the ID table cannot bridge: unique name on that
    # team's roster that week. Ambiguous names are left unmatched.
    named = {}
    for n, w, t, s, pfr, g in rosters[["full_name", "week", "team", "status", "pfr_id", "gsis_id"]] \
            .itertuples(index=False):
        named.setdefault((_name(n), w, t), []).append((s, pfr, g))
    by_teams = _games_by_teams(snaps)

    rows, audit = [], {"games": 0, "games_without_snap_counts": [], "matched_by_id": 0,
                       "matched_by_name": 0, "unmatched": 0, "defenses": 0}
    for game_id, game in sorted(games.items()):
        teams = {_team(p["team"]) for p in game["players"].values()}
        candidates = by_teams.get(frozenset(teams), [])
        if not candidates or "kickoff_utc" not in game:
            audit["games_without_snap_counts"].append(game_id)
            continue
        # Week 1 opens Thursday September 10, 2026; Tuesday starts each week.
        kickoff = pd.Timestamp(game["kickoff_utc"]).tz_convert("America/Los_Angeles")
        week = (kickoff.normalize().tz_localize(None) - pd.Timestamp("2026-09-08")).days // 7 + 1
        matches = [g for w, g in candidates if w == week]
        if len(matches) != 1:
            audit["games_without_snap_counts"].append(game_id)
            continue
        nflverse_game, audit["games"] = matches[0], audit["games"] + 1
        for key, player in sorted(game["players"].items()):
            team = _team(player["team"])
            if player["pos"] == "DEF":                  # a team always takes the field
                audit["defenses"] += 1
                continue
            gsis = yahoo_to_gsis.get(key.split(":", 1)[-1]) if key.startswith("yahoo:") else None
            found = roster_index.get((gsis, week, team))
            if found:
                audit["matched_by_id"] += 1
            else:
                options = named.get((_name(player.get("name")), week, team), [])
                found = options[0] if len(options) == 1 else None
                audit["matched_by_name" if found else "unmatched"] += 1
            if not found:
                continue                                 # unknown: the grader keeps it missing
            status, pfr, gsis = found
            offense, special = snap_index.get((nflverse_game, pfr), (0, 0))
            stat_fp = stat_index.get((nflverse_game, gsis))
            rows.append({"game_id": game_id, "player_key": key, "nflverse_game_id": nflverse_game,
                         "snaps": int(offense + special), "offense_snaps": int(offense),
                         "roster_status": status if isinstance(status, str) else "",
                         "stat_fp": "" if stat_fp is None else round(float(stat_fp), 2)})
    return pd.DataFrame(rows, columns=COLUMNS), audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--archive", default=str(ARCHIVE))
    parser.add_argument("--output", required=True)
    for name in ("snaps", "rosters", "ids", "stats"):
        parser.add_argument(f"--{name}", help=f"local CSV in place of the nflverse {name} download")
    args = parser.parse_args(argv)
    urls = sources(args.season)
    frames = {name: pd.read_csv(getattr(args, name) or urls[name], dtype=str)
              for name in ("snaps", "rosters", "ids", "stats")}
    archive = Path(args.archive)
    games = archived_players(archive, load_exclusions(archive / "excluded_snapshots.json"))
    frame, audit = build(games, frames["snaps"], frames["rosters"], frames["ids"], frames["stats"])
    frame.to_csv(args.output, index=False)
    print({**audit, "games_without_snap_counts": len(audit["games_without_snap_counts"]),
           "rows": len(frame)})


if __name__ == "__main__":
    main()
