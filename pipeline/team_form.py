"""Each team's recent form, shown as context on ats.html.

Win probability: a team's game value is its average win probability over every play (nflverse's
`home_wp`, which ignores the point spread). The figure is an exponentially
weighted average of this season's finished games. Over 2006-2026 the team with
the better figure covered 50.1% of 4,427 games, because the line already
contains it.

Against the spread: the same average of final margin minus closing spread.
Over 2001-2026 the team with the better figure covered 49.7% of about 5,450
games. Neither figure changes a price or a pick.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.ats_research import _pandas, _team

# ------------------------------------------------------------------ settings
HALF_LIFE = 4.0      # team games; 2 and 8 gave the same answer
MIN_GAMES = 3


def load_games(season: int) -> pd.DataFrame:
    """One row per finished regular-season game: week, teams, average home_wp."""
    import nflreadpy as nfl
    plays = nfl.load_pbp([int(season)]).select(
        ["game_id", "season_type", "week", "home_team", "away_team", "home_wp"])
    plays = _pandas(plays)
    plays = plays[plays["season_type"].eq("REG") & plays["home_wp"].notna()]
    return plays.groupby(["game_id", "week", "home_team", "away_team"], as_index=False)["home_wp"].mean()


def _recent(history: dict[str, list[float]], digits: int) -> dict[str, float]:
    out = {}
    for team, values in history.items():
        if len(values) >= MIN_GAMES:
            weights = 0.5 ** (np.arange(len(values))[::-1] / HALF_LIFE)
            out[team] = round(float(np.average(values, weights=weights)), digits)
    return out


def recent_wp(games: pd.DataFrame) -> dict[str, float]:
    history: dict[str, list[float]] = {}
    for game in games.sort_values("week").itertuples(index=False):
        history.setdefault(_team(game.home_team), []).append(game.home_wp)
        history.setdefault(_team(game.away_team), []).append(1 - game.home_wp)
    return _recent(history, 3)


def recent_ats(history_games: pd.DataFrame, season: int) -> dict[str, float]:
    """Points by which each team has beaten (+) or missed (-) its closing spread."""
    games = history_games[history_games["season"] == season].sort_values("week")
    history: dict[str, list[float]] = {}
    for home, away, beat in zip(games["home_team"], games["away_team"], games["margin"] - games["spread_line"]):
        history.setdefault(home, []).append(beat)
        history.setdefault(away, []).append(-beat)
    return _recent(history, 1)
