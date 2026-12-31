"""Each team's recent in-game win probability, shown as context on ats.html.

A team's game value is its average win probability over every play (nflverse's
`home_wp`, which ignores the point spread). The figure is an exponentially
weighted average of this season's finished games. It never changes a price or
a pick: over 2006-2026 the team with the better figure covered 50.1% of 4,427
games, because the line already contains it.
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


def recent_wp(games: pd.DataFrame) -> dict[str, float]:
    history: dict[str, list[float]] = {}
    for game in games.sort_values("week").itertuples(index=False):
        history.setdefault(_team(game.home_team), []).append(game.home_wp)
        history.setdefault(_team(game.away_team), []).append(1 - game.home_wp)
    out = {}
    for team, values in history.items():
        if len(values) >= MIN_GAMES:
            weights = 0.5 ** (np.arange(len(values))[::-1] / HALF_LIFE)
            out[team] = round(float(np.average(values, weights=weights)), 3)
    return out
