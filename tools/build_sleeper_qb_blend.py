#!/usr/bin/env python3
"""Build the Sleeper + QB blend: walk-forward backtest and the upcoming week's board.

Research only, no demonstrated edge, not betting advice. The model is described
in pipeline/sleeper_qb_blend.py. Sources:

* nflverse schedules (scores, closing spread_line and moneylines, recorded
  starting QBs) and weekly team stats (pass/rush EPA), 2005 onward;
* Sleeper weekly projections with each week's team, 2021 onward
  (api.sleeper.com/projections), cached under backtest_cache/sleeper_qb_blend/
  once a week is complete. Past weeks are fetched as Sleeper serves them now,
  which may differ from what it served before kickoff.

Writes model/sleeper_qb_blend/report.json (settings, latest fit, backtest by
season, the upcoming board) and games.csv (every game from 2022 with its
margins, probability, line, pick and result).

Starters for games not yet played: an override (--qb KC="Patrick Mahomes"),
else each team's highest-projected QB in Sleeper's projections for that week
(Sleeper projects inactive and benched QBs near zero), else the team's most
recent starter. A name not seen before starts at the new-QB prior.

--track freezes picks for live tracking (the Sleeper + QB blend workflow runs
it): each run keeps the latest pregame row per game in live_pending.json, and
the first run after kickoff appends the last row captured before kickoff to
the append-only ledger.jsonl. report.json's "live" block grades the ledger.

    python tools/build_sleeper_qb_blend.py
    python tools/build_sleeper_qb_blend.py --season 2026 --qb BUF="Josh Allen"
    python tools/build_sleeper_qb_blend.py --track
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import ats_research as ats  # noqa: E402
from pipeline import sleeper_qb_blend as sqb  # noqa: E402
from pipeline.showdown_backtest import _pandas, _team  # noqa: E402

SLEEPER_URL = ("https://api.sleeper.com/projections/nfl/{season}/{week}?season_type=regular"
               "&position[]=QB&position[]=RB&position[]=WR&position[]=TE&position[]=DEF")


def sleeper_week(season: int, week: int, complete: bool, cache_dir: Path, refresh=False) -> list[dict]:
    """Slim Sleeper projection rows (team, pos, fp) for one week; cached once the week is complete."""
    path = cache_dir / f"sleeper_{season}_{week:02d}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    request = urllib.request.Request(SLEEPER_URL.format(season=season, week=week),
                                     headers={"User-Agent": "nfl-top25-rankings/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                rows = json.loads(response.read())
            break
        except Exception:  # noqa: BLE001 - retried, then raised
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    slim = []
    for r in rows:
        player = r.get("player") or {}
        name = " ".join(x for x in (player.get("first_name"), player.get("last_name")) if x) or None
        slim.append({"team": r.get("team"), "pos": player.get("position"), "name": name,
                     "fp": (r.get("stats") or {}).get("pts_half_ppr")})
    if complete:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(slim))
    time.sleep(0.3)
    return slim


def with_retries(fetch, what: str, attempts: int = 4):
    """nflverse release downloads are sometimes cut short (seen on GitHub runners); retry each one."""
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            if attempt == attempts:
                raise
            print(f"  {what}: attempt {attempt} failed ({str(exc)[:120]}); retrying")
            time.sleep(5 * attempt)


def load_team_stats(seasons, current: int, cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    """Weekly team stats, one nflverse file per season, each retried on its own.
    Completed seasons are cached as parquet; the current season is always refetched."""
    import nflreadpy as nfl
    frames = []
    for season in seasons:
        path = cache_dir / f"team_stats_{season}.parquet"
        if season < current and path.exists() and not refresh:
            frames.append(pd.read_parquet(path))
            continue
        frame = with_retries(lambda: _pandas(nfl.load_team_stats([season], summary_level="week")),
                             f"nflverse team stats {season}")
        if season < current:
            cache_dir.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
        frames.append(frame)
    ts = pd.concat(frames, ignore_index=True)
    ts = ts[ts["season_type"].eq("REG")].copy()
    ts["team"] = ts["team"].map(_team)
    dropbacks = (ts.attempts + ts.sacks_suffered).clip(lower=1)
    ts["pepa"] = ts.passing_epa / dropbacks
    ts["repa"] = ts.rushing_epa / ts.carries.clip(lower=1)
    return ts.set_index(["game_id", "team"])[["pepa", "repa"]]


def target_week(schedule: pd.DataFrame, season: int):
    """The earliest week of `season` with a game not yet final (None after the season)."""
    open_games = schedule[schedule.season.eq(season) & schedule.home_score.isna()]
    return int(open_games.week.min()) if len(open_games) else None


def parse_overrides(items) -> dict:
    out = {}
    for item in items or []:
        team, _, name = item.partition("=")
        if not name:
            raise SystemExit(f"--qb expects TEAM=Name, got {item!r}")
        out[_team(team.strip())] = name.strip().strip('"')
    return out


def _clean(row: dict) -> dict:
    out = {}
    for k in sqb.LIVE_FIELDS:
        v = row.get(k)
        if isinstance(v, (float, np.floating)):
            v = None if np.isnan(v) else round(float(v), 4)
        elif isinstance(v, np.integer):
            v = int(v)
        out[k] = v
    return out


def track(board: pd.DataFrame, schedule: pd.DataFrame, out: Path, now: pd.Timestamp) -> dict:
    """Update live_pending.json and the append-only ledger.jsonl, then grade the ledger."""
    pending_path, ledger_path = out / "live_pending.json", out / "ledger.jsonl"
    pending = json.loads(pending_path.read_text()) if pending_path.exists() else {}
    ledger = [json.loads(l) for l in ledger_path.read_text().splitlines() if l.strip()] if ledger_path.exists() else []
    fresh = []
    for r in board.to_dict("records"):
        if r.get("kickoff_utc") is None or pd.isna(r.get("blend_margin")):
            continue
        fresh.append(_clean({**r, "captured_utc": now.isoformat(timespec="seconds")}))
    pending, frozen = sqb.update_live(pending, {r["game_id"] for r in ledger}, fresh, now)
    if frozen:
        with ledger_path.open("a") as fh:
            for row in frozen:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
        ledger += frozen
    pending_path.write_text(json.dumps(pending, indent=1, sort_keys=True, allow_nan=False) + "\n")
    graded = sqb.grade_live(ledger, schedule)
    graded.update(since=sqb.LIVE_SINCE, pending=len(pending), frozen_this_run=[r["game_id"] for r in frozen])
    return graded


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    now = datetime.now(timezone.utc)
    parser.add_argument("--season", type=int, default=now.year if now.month >= 3 else now.year - 1)
    parser.add_argument("--qb", action="append", metavar="TEAM=NAME", help="starter for a game not yet played")
    parser.add_argument("--out", type=Path, default=sqb.OUTPUT_DIR)
    parser.add_argument("--refresh", action="store_true", help="refetch cached Sleeper weeks")
    parser.add_argument("--track", action="store_true",
                        help="freeze pregame rows into live_pending.json / ledger.jsonl and grade them")
    args = parser.parse_args(argv)
    overrides = parse_overrides(args.qb)

    schedule = with_retries(lambda: ats.load_schedule(range(sqb.STATS_FIRST_SEASON, args.season + 1)),
                            "nflverse schedules")
    for col in ("home_qb_id", "away_qb_id"):
        schedule.loc[schedule.home_score.isna(), col] = np.nan   # an unplayed game has no recorded starter
    week = target_week(schedule, args.season)
    played = schedule.home_score.notna() & schedule.away_score.notna()
    keep = played | (schedule.season.eq(args.season) & schedule.week.eq(week))
    games = schedule[keep].sort_values(["season", "week", "game_id"]).reset_index(drop=True)

    stats = load_team_stats(range(sqb.STATS_FIRST_SEASON, args.season + 1), args.season, sqb.CACHE_DIR, args.refresh)
    for side, col in (("h", "home_team"), ("a", "away_team")):
        vals = stats.reindex(list(zip(games.game_id, games[col])))
        games[f"{side}_pepa"] = vals["pepa"].to_numpy()
        games[f"{side}_repa"] = vals["repa"].to_numpy()
    games = games.rename(columns={"home_qb_id": "home_qb", "away_qb_id": "away_qb"})
    names = {}
    for side in ("home", "away"):
        pairs = schedule[[f"{side}_qb_id", f"{side}_qb_name"]].dropna()
        names.update(zip(pairs[f"{side}_qb_id"], pairs[f"{side}_qb_name"]))
    sleeper_rows = {}
    for (season, wk), grp in games[games.season >= sqb.SLEEPER_FIRST_SEASON].groupby(["season", "week"]):
        complete = bool(grp.home_score.notna().all()) and not (season == args.season and wk == week)
        sleeper_rows[(int(season), int(wk))] = sleeper_week(int(season), int(wk), complete, sqb.CACHE_DIR, args.refresh)
    projected = sqb.projected_starters(sleeper_rows.get((args.season, week), []), names) if week else {}
    games = sqb.expected_starters(games, overrides, names, projected)

    print(f"{len(games)} games {games.season.min()}-{args.season}"
          + (f"; upcoming: {args.season} week {week}" if week else "; season complete"))
    filt = sqb.run_filters(games)
    games = games.join(filt)
    games["qb"] = sqb.qb_margins(games, filt)

    strengths = {k: sqb.team_strength(rows) for k, rows in sleeper_rows.items()}
    games["sleeper"] = sqb.sleeper_margins(games, strengths)

    fitted, last_fit = sqb.blend(games)
    games = games.join(fitted)
    games["line"] = games.spread_line
    games["market_p_home"] = np.where(games.home_moneyline.notna() & games.away_moneyline.notna(),
                                      sqb.no_vig_home(games.home_moneyline.fillna(-110), games.away_moneyline.fillna(-110)),
                                      np.nan)

    # ---- outputs
    shown = games[games.season >= sqb.BLEND_FIRST_SEASON].copy()
    label = lambda q: names.get(q, q[4:].title() if isinstance(q, str) and q.startswith("new:") else q)
    shown["home_qb_name"] = shown.home_qb.map(label)
    shown["away_qb_name"] = shown.away_qb.map(label)
    pick = [(_h if sqb.ats_pick(m, l) > 0 else _a) if pd.notna(m) and pd.notna(l) else None
            for m, l, _h, _a in zip(shown.blend_margin, shown.line, shown.home_team, shown.away_team)]
    shown["ats_pick"] = pick
    shown["ats_result"] = [ats.grade(sqb.ats_pick(m, l), hs - as_, l)
                           if pd.notna(m) and pd.notna(l) and pd.notna(hs) else None
                           for m, l, hs, as_ in zip(shown.blend_margin, shown.line, shown.home_score, shown.away_score)]
    shown["kickoff_utc"] = [k.isoformat() if k is not None else None
                            for k in (ats.kickoff_utc(d, t) for d, t in zip(shown.gameday, shown.gametime))]
    cols = ["season", "week", "game_id", "gameday", "kickoff_utc", "away_team", "home_team", "away_qb_name",
            "home_qb_name", "away_qb_source", "home_qb_source",
            "sleeper", "qb", "blend_margin", "p_home", "line", "market_p_home", "home_moneyline",
            "away_moneyline", "ats_pick", "away_score", "home_score", "ats_result"]
    args.out.mkdir(parents=True, exist_ok=True)
    shown[cols].round(4).to_csv(args.out / "games.csv", index=False)

    graded = shown[shown.blend_margin.notna() & shown.home_score.notna()]
    backtest = {"by_season": {str(int(s)): sqb.score(g) for s, g in graded.groupby("season")},
                "all": sqb.score(graded), "break_even": ats.BREAK_EVEN}
    board = shown[shown.home_score.isna()]
    live = None
    if args.track:
        live = track(board, schedule, args.out, pd.Timestamp(now))
    report = {
        "schema": sqb.SCHEMA, "built_utc": now.isoformat(timespec="seconds"), "season": args.season,
        "week": week, "disclaimer": sqb.DISCLAIMER,
        "settings": {"qb_filter": sqb.QB_FILTER, "rush_filter": sqb.RUSH_FILTER,
                     "blend_first_season": sqb.BLEND_FIRST_SEASON, "min_blend_games": sqb.MIN_BLEND_GAMES,
                     "qb_overrides": overrides},
        "latest_fit": last_fit,
        "backtest": backtest,
        "live": live,
        "board": [{k: (None if pd.isna(v) else (round(v, 4) if isinstance(v, float) else v))
                   for k, v in r.items()} for r in board[cols].to_dict("records")],
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")

    # ---- console summary
    print(f"latest fit: {json.dumps(last_fit)}")
    print("backtest (raw ATS vs closing line | log loss model vs market):")
    for s, sc in [*backtest["by_season"].items(), ("all", backtest["all"])]:
        r, ml = sc["ats_raw"], sc.get("moneyline") or {}
        if not r["wins"] + r["losses"]:
            continue
        print(f"  {s:>4}: {r['wins']}-{r['losses']}-{r['pushes']} {100 * r['cover_rate']:.1f}%"
              f" | LL {ml.get('log_loss')} vs {ml.get('market_log_loss')}")
    if len(board):
        print(f"\n{args.season} week {week} board (margin = home minus away; pick vs closing spread_line):")
        for r in board.itertuples():
            line = "-" if pd.isna(r.line) else f"{r.line:+.1f}"
            print(f"  {r.away_team} ({r.away_qb_name}) @ {r.home_team} ({r.home_qb_name}): "
                  f"margin {r.blend_margin:+.1f}, P(home) {r.p_home:.3f}, line {line}"
                  + (f", pick {r.ats_pick}" if r.ats_pick else ""))
    if live is not None:
        r = live.get("ats_vs_captured_line") or {}
        print(f"\nlive since {sqb.LIVE_SINCE}: {live['games']} frozen, {live['graded']} graded"
              + (f"; ATS {r['wins']}-{r['losses']}-{r['pushes']}" if r else "")
              + f"; {live['pending']} pending")
    print(f"\nwrote {args.out / 'report.json'} and {args.out / 'games.csv'}")
    print(sqb.DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
