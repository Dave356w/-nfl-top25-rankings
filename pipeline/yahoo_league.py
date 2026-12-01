"""Read a Yahoo Fantasy Football league: settings, teams, matchups, rosters, free agents.

Yahoo's season-long API needs OAuth 2.0. A one-time authorization
(`tools/yahoo_auth.py`) turns an app's client id and secret into a long-lived
refresh token; every run trades that refresh token for a one-hour access token.
The three values come from the environment, so a workflow passes them in from
repository secrets and nothing sensitive lives in the repo:

    YAHOO_CLIENT_ID, YAHOO_CLIENT_SECRET, YAHOO_REFRESH_TOKEN   (required)
    YAHOO_LEAGUE_ID   league number from the league's URL (optional when the
                      account is in exactly one NFL league this season)

This module only fetches and flattens. Projecting the players and judging the
matchups is `pipeline/league.py`'s job, so the parsing can be tested against
fixtures without a network.
"""

from __future__ import annotations

import base64
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://fantasysports.yahooapis.com/fantasy/v2"
TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"
AUTH_URL = "https://api.login.yahoo.com/oauth2/request_auth"
ENV_KEYS = ("YAHOO_CLIENT_ID", "YAHOO_CLIENT_SECRET", "YAHOO_REFRESH_TOKEN")
# Yahoo's stat id for a reception, in the league's stat_modifiers.
RECEPTION_STAT_ID = "11"
# Yahoo returns at most 25 players per page.
PAGE_SIZE = 25
# How many available players to look at per position. Yahoo ranks them by
# season production; our projection re-ranks them for this week.
FREE_AGENT_LIMITS = {"QB": 25, "RB": 50, "WR": 50, "TE": 25, "K": 25, "DEF": 25}
BENCH_SLOTS = frozenset({"BN", "IR", "IR+", "NA"})


class YahooError(RuntimeError):
    """A Yahoo request failed or returned something unusable."""


def configured(env=None) -> bool:
    env = os.environ if env is None else env
    return all(str(env.get(key) or "").strip() for key in ENV_KEYS)


# ---------------------------------------------------------------- transport
class Client:
    """A minimal Yahoo Fantasy API client: refresh-token auth and JSON GETs."""

    def __init__(self, client_id: str, client_secret: str, refresh_token: str,
                 timeout: float = 30, opener=urlopen):
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.timeout = timeout
        self._open = opener
        self._token = None
        self._expires = 0.0
        self.calls = 0

    @classmethod
    def from_env(cls, env=None, **kwargs) -> "Client":
        env = os.environ if env is None else env
        if not configured(env):
            raise YahooError("Yahoo league not configured: set " + ", ".join(ENV_KEYS))
        return cls(*(str(env[key]).strip() for key in ENV_KEYS), **kwargs)

    def _basic(self) -> str:
        raw = f"{self.client_id}:{self.client_secret}".encode()
        return "Basic " + base64.b64encode(raw).decode()

    def token(self) -> str:
        if self._token and time.time() < self._expires - 60:
            return self._token
        body = urlencode({"grant_type": "refresh_token", "redirect_uri": "oob",
                          "refresh_token": self.refresh_token}).encode()
        request = Request(TOKEN_URL, data=body, method="POST", headers={
            "Authorization": self._basic(),
            "Content-Type": "application/x-www-form-urlencoded",
        })
        try:
            with self._open(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:200] if hasattr(exc, "read") else ""
            raise YahooError(f"Yahoo token refresh failed (HTTP {exc.code}): {detail}") from exc
        except (URLError, OSError, ValueError) as exc:
            raise YahooError(f"Yahoo token refresh failed: {exc}") from exc
        token = payload.get("access_token")
        if not token:
            raise YahooError("Yahoo token refresh returned no access token")
        self._token = token
        self._expires = time.time() + float(payload.get("expires_in") or 3600)
        return token

    def get(self, path: str, attempts: int = 3) -> dict:
        """GET `path` under the API root and return its `fantasy_content`."""
        url = f"{API}/{path.lstrip('/')}"
        url += ("&" if "?" in url else "?") + "format=json"
        last = None
        for attempt in range(attempts):
            request = Request(url, headers={"Authorization": f"Bearer {self.token()}",
                                            "Accept": "application/json"})
            try:
                self.calls += 1
                with self._open(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                content = data.get("fantasy_content")
                if content is None:
                    raise YahooError(f"No fantasy_content in response to {path}")
                return content
            except HTTPError as exc:
                last = exc
                if exc.code == 401:
                    self._token = None  # expired mid-run; refresh and retry
                elif exc.code not in (429, 500, 502, 503, 504):
                    detail = exc.read().decode("utf-8", "replace")[:300] if hasattr(exc, "read") else ""
                    raise YahooError(f"Yahoo GET {path} failed (HTTP {exc.code}): {detail}") from exc
            except (URLError, OSError, ValueError) as exc:
                last = exc
            time.sleep(1.5 * (attempt + 1))
        raise YahooError(f"Yahoo GET {path} failed after {attempts} attempts: {last}")


# ------------------------------------------------------------------ parsing
def merge(value) -> dict:
    """Flatten Yahoo's list-of-fragments shape into one dict.

    A Yahoo resource is a list whose items are small dicts, empty lists and
    nested lists of small dicts (``[[{"player_key": ...}, {"name": ...}], {...}]``).
    Merging them in order gives one record with every field.
    """
    out: dict = {}
    if isinstance(value, dict):
        return dict(value)
    for item in value or []:
        if isinstance(item, dict):
            out.update(item)
        elif isinstance(item, list):
            out.update(merge(item))
    return out


def collection(value, name: str) -> list:
    """The items of a Yahoo collection ``{"0": {name: ...}, "1": ..., "count": n}``."""
    if isinstance(value, list):  # an empty collection comes back as []
        value = merge(value)
    if not isinstance(value, dict):
        return []
    items = []
    keys = sorted((k for k in value if str(k).isdigit()), key=int)
    for key in keys:
        entry = value[key]
        if isinstance(entry, dict) and name in entry:
            items.append(entry[name])
    return items


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _total(value):
    """`{"total": "12.3"}` or a bare number -> float or None."""
    if isinstance(value, dict):
        return _float(value.get("total"))
    return _float(value)


def parse_leagues(content: dict) -> list[dict]:
    """Leagues from `/users;use_login=1/games;game_keys=nfl/leagues`."""
    leagues = []
    for user in collection(content.get("users"), "user"):
        for game in collection(merge(user).get("games"), "game"):
            game = merge(game)
            for league in collection(game.get("leagues"), "league"):
                league = merge(league)
                leagues.append({
                    "league_key": league.get("league_key"),
                    "league_id": str(league.get("league_id") or ""),
                    "name": league.get("name"),
                    "season": _int(league.get("season") or game.get("season")),
                    "current_week": _int(league.get("current_week")),
                })
    return [league for league in leagues if league["league_key"]]


def parse_settings(content: dict) -> dict:
    league = merge(content.get("league"))
    settings = league.get("settings")
    settings = merge(settings) if isinstance(settings, list) else dict(settings or {})
    positions = []
    for entry in settings.get("roster_positions") or []:
        position = entry.get("roster_position", entry) if isinstance(entry, dict) else {}
        name = str(position.get("position") or "").strip()
        count = _int(position.get("count")) or 0
        if name and count:
            positions.append({"position": name, "count": count})
    reception = None
    modifiers = (settings.get("stat_modifiers") or {}).get("stats") or []
    for entry in modifiers:
        stat = entry.get("stat", entry) if isinstance(entry, dict) else {}
        if str(stat.get("stat_id")) == RECEPTION_STAT_ID:
            reception = _float(stat.get("value"))
    categories = (settings.get("stat_categories") or {}).get("stats") or []
    scores_receptions = any(
        str((entry.get("stat", entry) if isinstance(entry, dict) else {}).get("stat_id"))
        == RECEPTION_STAT_ID for entry in categories)
    if reception is None and categories and not scores_receptions:
        reception = 0.0
    return {
        "league_key": league.get("league_key"),
        "name": league.get("name"),
        "season": _int(league.get("season")),
        "current_week": _int(league.get("current_week")),
        "start_week": _int(league.get("start_week")),
        "end_week": _int(league.get("end_week")),
        "scoring_type": league.get("scoring_type"),
        "num_teams": _int(league.get("num_teams")),
        "roster_positions": positions,
        "reception_points": reception,
    }


def _team(raw) -> dict:
    team = merge(raw)
    owned = team.get("is_owned_by_current_login")
    return {
        "team_key": team.get("team_key"),
        "team_id": str(team.get("team_id") or ""),
        "name": team.get("name"),
        "mine": str(owned) == "1" or owned is True,
        "points": _total(team.get("team_points")),
        "yahoo_projected": _total(team.get("team_projected_points")),
        "win_probability": _float(team.get("win_probability")),
        "_raw": team,
    }


def parse_teams(content: dict) -> list[dict]:
    league = merge(content.get("league"))
    teams = [_team(raw) for raw in collection(league.get("teams"), "team")]
    for team in teams:
        team.pop("_raw")
    return [team for team in teams if team["team_key"]]


def parse_scoreboard(content: dict) -> list[dict]:
    league = merge(content.get("league"))
    board = league.get("scoreboard") or {}
    if isinstance(board, list):
        board = merge(board)
    # The matchups sit under the scoreboard's "0" key.
    inner = board.get("0", board) if isinstance(board, dict) else {}
    matchups = []
    for raw in collection(inner.get("matchups"), "matchup"):
        matchup = merge(raw) if isinstance(raw, list) else raw
        teams_block = matchup.get("0", {}).get("teams") if isinstance(matchup.get("0"), dict) else matchup.get("teams")
        teams = [_team(team) for team in collection(teams_block, "team")]
        for team in teams:
            team.pop("_raw")
        matchups.append({
            "week": _int(matchup.get("week")),
            "status": matchup.get("status"),
            "is_playoffs": str(matchup.get("is_playoffs")) == "1",
            "teams": teams,
        })
    return matchups


def _player(raw) -> dict:
    player = merge(raw)
    name = player.get("name") or {}
    eligible = [entry.get("position") for entry in (player.get("eligible_positions") or [])
                if isinstance(entry, dict) and entry.get("position")]
    selected = None
    for entry in player.get("selected_position") or []:
        if isinstance(entry, dict) and entry.get("position"):
            selected = entry["position"]
    percent = player.get("percent_owned")
    if isinstance(percent, list):
        percent = merge(percent)
    ownership = player.get("ownership") or {}
    position = player.get("primary_position") or str(player.get("display_position") or "").split(",")[0]
    full = name.get("full") if isinstance(name, dict) else name
    if position == "DEF" and player.get("editorial_team_full_name"):
        full = player["editorial_team_full_name"]
    return {
        "player_key": player.get("player_key"),
        "player_id": str(player.get("player_id") or ""),
        "name": full,
        "team": str(player.get("editorial_team_abbr") or "").upper(),
        "position": str(position or "").upper(),
        "eligible": eligible,
        "selected": selected,
        "status": player.get("status") or None,
        "bye_week": _int((player.get("bye_weeks") or {}).get("week")),
        "percent_owned": _float(percent.get("value")) if isinstance(percent, dict) else None,
        "ownership_type": ownership.get("ownership_type") if isinstance(ownership, dict) else None,
        "waiver_date": ownership.get("waiver_date") if isinstance(ownership, dict) else None,
        "points": _total(player.get("player_points")),
    }


def parse_players(value) -> list[dict]:
    players = [_player(raw) for raw in collection(value, "player")]
    return [player for player in players if player["player_key"]]


def parse_roster(content: dict) -> list[dict]:
    team = merge(content.get("team"))
    roster = team.get("roster") or {}
    if isinstance(roster, list):
        roster = merge(roster)
    inner = roster.get("0", roster) if isinstance(roster, dict) else {}
    return parse_players(inner.get("players"))


def parse_league_players(content: dict) -> list[dict]:
    league = merge(content.get("league"))
    return parse_players(league.get("players"))


# ----------------------------------------------------------------- fetching
def resolve_league_key(client: Client, league_id: str | None = None) -> str:
    """The league key for `league_id`, or the account's only NFL league."""
    leagues = parse_leagues(client.get("users;use_login=1/games;game_keys=nfl/leagues"))
    if league_id:
        wanted = str(league_id).strip()
        if ".l." in wanted:
            return wanted
        for league in leagues:
            if league["league_id"] == wanted:
                return league["league_key"]
        raise YahooError(f"League {wanted} is not among this account's NFL leagues: "
                         + ", ".join(f"{l['name']} ({l['league_id']})" for l in leagues))
    if len(leagues) == 1:
        return leagues[0]["league_key"]
    if not leagues:
        raise YahooError("This Yahoo account has no NFL leagues this season")
    raise YahooError("Several NFL leagues; set YAHOO_LEAGUE_ID to one of: "
                     + ", ".join(f"{l['name']} ({l['league_id']})" for l in leagues))


def fetch_free_agents(client: Client, league_key: str, limits: dict | None = None) -> list[dict]:
    """Available players (free agents and waivers), deepest at the flex positions."""
    seen, players = set(), []
    for position, limit in (limits or FREE_AGENT_LIMITS).items():
        for start in range(0, int(limit), PAGE_SIZE):
            count = min(PAGE_SIZE, int(limit) - start)
            path = (f"league/{league_key}/players;status=A;position={position};sort=AR;"
                    f"start={start};count={count};out=percent_owned,ownership")
            page = parse_league_players(client.get(path))
            for player in page:
                if player["player_key"] not in seen:
                    seen.add(player["player_key"])
                    players.append(player)
            if len(page) < count:
                break
    return players


def fetch_points(client: Client, league_key: str, player_keys: list[str], week: int) -> dict:
    """Each player's Yahoo fantasy points so far this week, by player key."""
    points = {}
    keys = [key for key in dict.fromkeys(player_keys) if key]
    for start in range(0, len(keys), PAGE_SIZE):
        chunk = ",".join(keys[start:start + PAGE_SIZE])
        path = f"league/{league_key}/players;player_keys={chunk}/stats;type=week;week={week}"
        for player in parse_league_players(client.get(path)):
            if player["points"] is not None:
                points[player["player_key"]] = player["points"]
    return points


def fetch_percent_owned(client: Client, league_key: str, player_keys: list[str]) -> dict:
    """Yahoo-wide percent rostered, by player key: a rough season-long value signal."""
    owned = {}
    keys = [key for key in dict.fromkeys(player_keys) if key]
    for start in range(0, len(keys), PAGE_SIZE):
        chunk = ",".join(keys[start:start + PAGE_SIZE])
        path = f"league/{league_key}/players;player_keys={chunk}/percent_owned"
        for player in parse_league_players(client.get(path)):
            if player["percent_owned"] is not None:
                owned[player["player_key"]] = player["percent_owned"]
    return owned


def fetch_league(client: Client, league_id: str | None = None, week: int | None = None,
                 free_agent_limits: dict | None = None, live_points: bool = True) -> dict:
    """Everything the league page needs, flattened; any failure raises YahooError."""
    league_key = resolve_league_key(client, league_id)
    settings = parse_settings(client.get(f"league/{league_key}/settings"))
    week = int(week or settings.get("current_week") or 1)
    teams = parse_teams(client.get(f"league/{league_key}/teams"))
    matchups = parse_scoreboard(client.get(f"league/{league_key}/scoreboard;week={week}"))
    rosters = {}
    for team in teams:
        rosters[team["team_key"]] = parse_roster(
            client.get(f"team/{team['team_key']}/roster;week={week}"))
    free_agents = fetch_free_agents(client, league_key, free_agent_limits)
    rostered = [p["player_key"] for players in rosters.values() for p in players]
    try:
        owned = fetch_percent_owned(client, league_key, rostered)
    except YahooError:
        owned = {}  # only a tie-break for drop suggestions
    for players in rosters.values():
        for player in players:
            player["percent_owned"] = owned.get(player["player_key"], player["percent_owned"])
    points = fetch_points(client, league_key, rostered, week) if live_points else {}
    return {
        "league_key": league_key,
        "week": week,
        "settings": settings,
        "teams": teams,
        "matchups": matchups,
        "rosters": rosters,
        "free_agents": free_agents,
        "points": points,
        "calls": client.calls,
    }
