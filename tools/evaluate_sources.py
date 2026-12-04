#!/usr/bin/env python3
"""Weekly source-quality check: Sleeper vs ESPN vs CBS vs their mean.

For every completed week this season it scores each source's weekly half-PPR
projection against Sleeper's half-PPR actuals, plus the Sleeper+ESPN blend and
the three-way mean the pipeline publishes. Writes
``site/data/source_quality.json`` and, inside GitHub Actions, a job summary.

Guards (read these before trusting a number):

* Use the latest capture with all three sources before each team's actual
  kickoff. Evaluate refetched projections separately for teams without such a
  capture. Refetched forecasts may have been revised after kickoff.
* Sample is defined pregame: player-weeks where every source projects him and
  at least one projects >= MIN_PROJECTION. A player with no stat line scored 0.
  CBS lists ~100 per position, so this is fantasy-relevant players, not depth.
* CBS is rescaled to Sleeper per position-week from projections only, never
  from actuals.
* Uncertainty: paired MAE differences vs Sleeper with a player-cluster
  bootstrap, and a time split (first half of weeks vs second half).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import ats_research, cbs, espn, sleeper  # noqa: E402
from pipeline.projection_archive import load_exclusions  # noqa: E402

# ------------------------------------------------------------------ settings
SEASON = 2026
WEEK1_SUNDAY = date(2026, 9, 13)      # first-Sunday kickoff anchors the pregame cutoff
CUTOFF_UTC_HOUR = 17                  # Used only to decide which weeks are complete
MIN_PROJECTION = 5.0
BOOTSTRAPS = 2000
CACHE = ROOT / "source_eval_cache"    # past weeks never change; refetch is skipped
ARCHIVE = ROOT / "site" / "data" / "projection_archive"
OUTPUT = ROOT / "site" / "data" / "source_quality.json"
SOURCES = ["Sleeper", "ESPN", "CBS", "Sleeper+ESPN", "Mean of 3"]


def _get(url, headers=None, binary=False):
    last = None
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0 nfl-top25-rankings/1.0", **(headers or {})})
            with urlopen(req, timeout=60) as response:
                body = response.read()
                return body.decode("utf-8", errors="ignore") if binary else json.loads(body)
        except Exception as exc:  # retried, then raised
            last = exc
    raise RuntimeError(f"{url}: {last}")


def _cached(name, fetch):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if path.exists():
        return json.loads(path.read_text())
    value = fetch()
    path.write_text(json.dumps(value))
    return value


def cutoff(week: int) -> datetime:
    sunday = WEEK1_SUNDAY + timedelta(days=7 * (week - 1))
    return datetime(sunday.year, sunday.month, sunday.day, CUTOFF_UTC_HOUR, tzinfo=timezone.utc)


def completed_weeks(now=None) -> list[int]:
    now = now or datetime.now(timezone.utc)
    # A week is complete once its Monday game is over: Tuesday 12:00 UTC.
    return [w for w in range(1, 19) if cutoff(w) + timedelta(days=1, hours=19) <= now]


# ------------------------------------------------------------- pregame archive
ARCHIVE_SOURCES = ("sleeper_projections", "espn_projections", "cbs_projections")


def game_kickoffs(schedule):
    """Map each scheduled team-week to its kickoff, including early games."""
    return {(int(game.week), sleeper.normalize_team(team)): kickoff
            for game in schedule.itertuples()
            if (kickoff := ats_research.kickoff_utc(game.gameday, game.gametime)) is not None
            for team in (game.home_team, game.away_team)}


def archived_pregame(kickoffs, weeks, archive=None):
    """Select one common, complete pregame capture per scheduled team-week."""
    archive = ARCHIVE if archive is None else archive
    excluded = load_exclusions(archive / "excluded_snapshots.json")
    targets = {week: {team: time for (w, team), time in kickoffs.items() if w == week}
               for week in weeks}
    found = {}
    for path in sorted((archive / "snapshots").glob("*.json.gz")):
        try:
            snap = json.loads(gzip.decompress(path.read_bytes()))
            captured = pd.Timestamp(snap.get("captured_utc"))
        except (OSError, ValueError, TypeError):
            continue
        if snap.get("snapshot_id") in excluded or captured.tzinfo is None:
            continue
        model = snap.get("projection_model") or {}
        week = model.get("week")
        if (model.get("season") != SEASON or model.get("season_type", "regular") != "regular"
                or week not in targets):
            continue
        refs = snap.get("raw_input_refs") or {}
        if not all(refs.get(name) for name in ARCHIVE_SOURCES):
            continue
        for team, kickoff in targets[week].items():
            key = (week, team)
            if captured < kickoff and (key not in found or captured > found[key][0]):
                found[key] = (captured, tuple(refs[name] for name in ARCHIVE_SOURCES),
                              refs.get("sleeper_players"))
    return found


def week_samples(week, players, kickoffs, captures, archive=None):
    """Build disjoint archived and refetched samples for a completed week."""
    archive = ARCHIVE if archive is None else archive
    groups = {}
    for w, team in kickoffs:
        if week == w:
            capture = captures.get((week, team))
            groups.setdefault(capture[1:] if capture else None, set()).add(team)

    frames, errors = [], []
    for selection, teams in groups.items():
        origin = "refetched" if selection is None else "archived"
        roster = players
        try:
            raw = {}
            if selection is not None:
                refs, player_ref = selection
                raw = {name: json.loads(gzip.decompress((archive / ref).read_bytes()))
                       for name, ref in zip(ARCHIVE_SOURCES, refs)}
                raw["sleeper_projections"] = raw["sleeper_projections"][f"regular/{SEASON}/{week}"]
                if player_ref:
                    roster = sleeper.players_frame(
                        json.loads(gzip.decompress((archive / player_ref).read_bytes())))
            frame = prepare(week_frame(week, roster, raw))
        except Exception as exc:
            errors.append({"week": week, "origin": origin, "teams": sorted(teams)})
            print(f"week {week} {origin} ({', '.join(sorted(teams))}) skipped: {exc}")
            continue
        frames.append(frame[frame["Team"].isin(teams)].assign(origin=origin))
    return frames, errors


# ------------------------------------------------------------------ one week
def espn_week(week: int) -> pd.DataFrame:
    def fetch():
        filt = {"players": {"filterSlotIds": {"value": [0, 2, 4, 6, 17, 16]},
                "filterStatsForTopScoringPeriodIds": {"value": 2, "additionalValue": [f"11{SEASON}{week}"]},
                "limit": 2000, "sortPercOwned": {"sortAsc": False, "sortPriority": 1}}}
        raw = _get(espn.URL.format(season=SEASON, week=week),
                   {"X-Fantasy-Filter": json.dumps(filt, separators=(",", ":"))})
        frame = espn.projection_frame(raw, week, sleeper.normalize_name)
        return espn.compact(frame)
    return pd.DataFrame(_cached(f"espn_{week}.json", fetch))


def cbs_week(week: int) -> pd.DataFrame:
    def fetch():
        pages = {pos: cbs.fetch_page(pos, SEASON, week) for pos in cbs.PAGES}
        return cbs.projection_frame(pages, sleeper.normalize_name, sleeper.normalize_team).to_dict("records")
    return pd.DataFrame(_cached(f"cbs_{week}.json", fetch))


def week_frame(week: int, players: pd.DataFrame, pregame: dict) -> pd.DataFrame:
    sp = pregame.get("sleeper_projections")
    if sp is None:
        sp = _cached(f"sleeper_proj_{week}.json",
                     lambda: _get(f"{sleeper.BASE_URL}/projections/nfl/regular/{SEASON}/{week}"))
    stats = _cached(f"sleeper_stats_{week}.json",
                    lambda: _get(f"{sleeper.BASE_URL}/stats/nfl/regular/{SEASON}/{week}"))
    if not any((row or {}).get("pts_half_ppr") is not None for row in stats.values()):
        raise ValueError("Sleeper has no actual scores for the week")
    s = sleeper.projection_frame(sp).rename(columns={"Sleeper_FP": "Sleeper"})
    a = pd.DataFrame([(pid, (v or {}).get("pts_half_ppr")) for pid, v in stats.items()],
                     columns=["player_id", "Actual"])
    d = players.merge(s, on="player_id", how="left").merge(a, on="player_id", how="left")
    d["Key"] = np.where(d["Position"].eq("DEF"), d["player_id"], d["Key"])

    e_raw = pregame.get("espn_projections")
    e = pd.DataFrame(e_raw) if e_raw is not None else espn_week(week)
    e["Key"] = np.where(e["Position"].eq("DEF"), e["Team"], e["ESPN_Name"].map(sleeper.normalize_name))
    join_keys = ["Key", "Team", "Position"]
    e = e.rename(columns={"ESPN_FP": "ESPN"})[join_keys + ["ESPN"]]
    e = e.drop_duplicates(join_keys, keep=False)

    c_raw = pregame.get("cbs_projections")
    c = pd.DataFrame(c_raw) if c_raw is not None else cbs_week(week)
    c = c.rename(columns={"CBS_FP": "CBS_raw"})[join_keys + ["CBS_raw"]]
    c = c.drop_duplicates(join_keys, keep=False)

    d = d.merge(e, on=join_keys, how="left").merge(c, on=join_keys, how="left")
    d["week"] = week
    return d


# ------------------------------------------------------------------ scoring
def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    ok = d["Sleeper"].ge(3) & d["CBS_raw"].ge(3)
    ratio = (d["Sleeper"] / d["CBS_raw"]).where(ok)
    grp = d.assign(r=ratio).groupby(["week", "Position"])["r"]
    factor = grp.transform("median").where(grp.transform("count") >= 8, 1.0)
    d["CBS"] = d["CBS_raw"] * factor
    d["Actual"] = pd.to_numeric(d["Actual"], errors="coerce").fillna(0.0)
    d = d[d[["Sleeper", "ESPN", "CBS"]].gt(0).all(axis=1)
          & d[["Sleeper", "ESPN", "CBS"]].max(axis=1).ge(MIN_PROJECTION)].copy()
    d["Sleeper+ESPN"] = (d["Sleeper"] + d["ESPN"]) / 2
    d["Mean of 3"] = d[["Sleeper", "ESPN", "CBS"]].mean(axis=1)
    return d


def metrics(d: pd.DataFrame) -> list[dict]:
    if d.empty:
        return []
    rows = []
    for src in SOURCES:
        err = d[src] - d["Actual"]
        rho = [g[src].rank().corr(g["Actual"].rank()) for _, g in d.groupby(["week", "Position"])
               if len(g) >= 8 and g[src].nunique() > 1 and g["Actual"].nunique() > 1]
        slope = float(np.polyfit(d[src], d["Actual"], 1)[0]) if len(d) > 2 and d[src].nunique() > 1 else None
        rows.append({"source": src, "n": int(len(d)), "mae": round(float(err.abs().mean()), 3),
                     "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
                     "bias": round(float(err.mean()), 3),
                     "rank_rho": round(float(np.mean(rho)), 3) if rho else None,
                     "calibration_slope": round(slope, 3) if slope is not None else None})
    return rows


def paired_vs_sleeper(d: pd.DataFrame, seed: int = 7) -> list[dict]:
    if d.empty:
        return []
    rng = np.random.default_rng(seed)
    ids = d["player_id"].to_numpy()
    groups = {p: np.flatnonzero(ids == p) for p in np.unique(ids)}
    keys = list(groups)
    base = (d["Sleeper"] - d["Actual"]).abs().to_numpy()
    out = []
    for src in SOURCES[1:]:
        diff = (d[src] - d["Actual"]).abs().to_numpy() - base
        boots = [diff[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])].mean()
                 for _ in range(BOOTSTRAPS)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"source": src, "mae_minus_sleeper": round(float(diff.mean()), 3),
                    "ci95": [round(float(lo), 3), round(float(hi), 3)],
                    "significant": bool(hi < 0 or lo > 0)})
    return out


def markdown(report: dict) -> str:
    def format_metric(value, spec):
        return format(value, spec) if value is not None else "—"

    lines = [f"### Projection source quality, {SEASON}"]
    for label, group in (("Archived before kickoff", report),
                         ("Refetched, pregame timing unverified", report.get("refetched"))):
        if group is None:
            continue
        n = group["sample"]["player_weeks"]
        lines += ["", f"**{label}** · {n} player-weeks"]
        if not n:
            continue
        lines += ["", "| Source | MAE | Bias | Rank ρ | Calib. |", "|---|---|---|---|---|"]
        for row in group["overall"]:
            rho = format_metric(row["rank_rho"], ".3f")
            slope = format_metric(row["calibration_slope"], ".2f")
            lines.append(f"| {row['source']} | {row['mae']:.2f} | {row['bias']:+.2f} | {rho} | {slope} |")
        if group.get("paired_vs_sleeper"):
            lines += ["", "MAE vs Sleeper (95% CI, player-cluster bootstrap)", ""]
            for r in group["paired_vs_sleeper"]:
                lo, hi = r["ci95"]
                lines.append(f"- {r['source']}: {r['mae_minus_sleeper']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        split = group.get("time_split")
        if split and split["test"]:
            lines += ["", f"Later sampled weeks {split['test_weeks']}: " + ", ".join(
                f"{r['source']} {r['mae']:.2f}" for r in split["test"])]
    return "\n".join(lines) + "\n"


def summarize(frame):
    weeks = sorted(int(week) for week in frame["week"].unique())
    half = weeks[len(weeks) // 2:]
    return {
        "weeks": weeks,
        "sample": {"player_weeks": len(frame), "players": int(frame["player_id"].nunique()),
                   "min_projection": MIN_PROJECTION},
        "overall": metrics(frame),
        "by_position": {pos: metrics(g) for pos, g in frame.groupby("Position") if len(g) >= 40},
        "paired_vs_sleeper": paired_vs_sleeper(frame),
        "time_split": {"test_weeks": half, "test": metrics(frame[frame["week"].isin(half)])}
        if len(weeks) >= 4 else None,
        "by_week_mae": {int(w): {s: round(float((g[s] - g["Actual"]).abs().mean()), 3) for s in SOURCES}
                        for w, g in frame.groupby("week")},
    }


def main() -> int:
    weeks = completed_weeks()
    if not weeks:
        print("No completed weeks yet.")
        return 0
    raw_players, _ = sleeper.fetch_players(ROOT / "sleeper_cache")
    players = sleeper.players_frame(raw_players)[["player_id", "Sleeper_Name", "Key", "Team", "Position"]]
    kickoffs = game_kickoffs(ats_research.load_schedule([SEASON]))
    captures = archived_pregame(kickoffs, weeks)
    frames, skipped = [], []
    for week in weeks:
        samples, errors = week_samples(week, players, kickoffs, captures)
        frames.extend(samples)
        skipped.extend(errors)
    if not frames:
        print("No week could be built.")
        return 1
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        print("Empty evaluation sample.")
        return 1
    report = {
        "schema": 2,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": SEASON,
        **summarize(data[data["origin"].eq("archived")]),
        "refetched": summarize(data[data["origin"].eq("refetched")]),
        "skipped_groups": skipped,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    text = markdown(report)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
