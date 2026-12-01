"""The league page's paste mode (`site/league-paste.js`), driven through Node.

Until Yahoo approves the app, the league page finds players by name in text
pasted from Yahoo's own pages. These tests pin how names are found -- full
names, Yahoo's "J. Smith" form, team defenses by their "Den - DEF" tag -- and
that the lineup, odds and waiver math sit on the lineup page's own optimizer.
"""

from __future__ import annotations

import json
import sys
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
sys.path.insert(0, str(ROOT))


def row(name, key, pos, team, mean, floor=None, ceiling=None, unavailable=None):
    return {"player": name, "key": key, "pos": pos, "team": team, "mean": mean,
            "floor": floor, "ceiling": ceiling, "unavailable": unavailable,
            "kickoff_utc": None, "locked": False}


ROWS = [
    row("C.J. Stroud", "cj stroud", "QB", "HOU", 17.0, 11.0, 27.0),
    row("Josh Allen", "josh allen", "QB", "BUF", 21.0, 14.0, 33.0),
    row("Bijan Robinson", "bijan robinson", "RB", "ATL", 19.8, 11.0, 36.0),
    row("Saquon Barkley", "saquon barkley", "RB", "PHI", 15.0, 8.0, 28.0),
    row("Kenneth Walker III", "kenneth walker", "RB", "KC", 12.0, 5.0, 25.0),
    row("Waiver Back", "waiver back", "RB", "DAL", 14.0, 7.0, 24.0),
    row("Jaylen Waddle", "jaylen waddle", "WR", "MIA", 9.0, 4.0, 18.0),
    row("Jaylen Warren", "jaylen warren", "RB", "PIT", 8.0, 4.0, 15.0),
    row("Ja'Marr Chase", "jamarr chase", "WR", "CIN", 16.0, 8.0, 29.0),
    row("Puka Nacua", "puka nacua", "WR", "LA", 0.0, unavailable="not projected this week"),
    row("Trey McBride", "trey mcbride", "TE", "ARI", 12.0, 6.0, 25.0),
    row("Tyler Bass", "tyler bass", "K", "BUF", 9.0, 5.0, 16.0),
    row("Denver Broncos", "denver broncos", "DEF", "DEN", 10.0, 4.0, 21.0),
    row("Jacksonville Jaguars", "jacksonville jaguars", "DEF", "JAC", 7.0, 3.0, 15.0),
    row("New York Giants", "new york giants", "DEF", "NYG", 6.0, 2.0, 13.0),
]
RULES = {"slots": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "DEF": 1, "FLEX": 1},
         "flexEligible": ["RB", "WR", "TE"]}

SCRIPT = r"""
const P = require(process.argv[1]);
const Picker = require(process.argv[2]);
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const index = P.buildIndex(input.rows);
const out = {};
for (const [name, text] of Object.entries(input.texts)) out[name] = P.parse(text, index).map(r => r.key);
const roster = input.rows.filter(r => input.roster.includes(r.key));
const lu = P.lineup(roster, input.rules);
out.lineup = {mean: lu.mean, sd: lu.sd, empty: lu.empty, starters: lu.starters.map(r => [r.slot, r.key])};
const playable = roster.filter(r => !r.unavailable);
out.picker = Picker.pick(playable, {slots: input.rules.slots, flexEligible: input.rules.flexEligible})
  .starters.map(r => [r.slot, r.key]);
out.win = [P.winProbability({mean: 110, sd: 20}, {mean: 100, sd: 20}),
           P.winProbability({mean: 100, sd: 20}, {mean: 110, sd: 20}),
           P.winProbability({mean: 100, sd: 0}, {mean: 100, sd: 0})];
const available = input.rows.filter(r => input.available.includes(r.key));
out.adds = P.adds(roster, available, input.rules).map(a => [a.add.key, a.drop.key, a.gain]);
out.normalize = ["Kenneth Walker III", "Ja'Marr Chase", "Amon-Ra St. Brown", "José Núñez Jr."].map(P.normalize);
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(NODE, "node is not installed")
class LeaguePasteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texts = {
            "yahoo_team_page": (
                "Pos\tOffense\tFan Pts\nQB\tC.J. Stroud\nHou - QB\tvs Ten\n"
                "RB\tBijan Robinson\nAtl - RB\nRB\tK. Walker III\nKC - RB\n"
                "WR\tJ. Waddle\nMia - WR\nW/R/T\tJaylen Warren\nPit - RB\n"
                "TE\tTrey McBride\nAri - TE\nK\tTyler Bass\nBuf - K\n"
                "DEF\tDenver\nDen - DEF\nBN\tPuka Nacua\nLAR - WR\n"),
            "initial_only": "J. Warren Pit - RB",
            "jaguars_tag": "Jacksonville\nJax - DEF",
            "nickname_is_not_enough": "W 24-17 vs Giants, Broncos bye next week",
            "accents_and_suffixes": "Ja’Marr Chase\nKenneth Walker",
        }
        payload = {
            "rows": ROWS, "texts": texts, "rules": RULES,
            "roster": ["cj stroud", "bijan robinson", "kenneth walker", "jaylen waddle",
                       "jaylen warren", "trey mcbride", "tyler bass", "denver broncos",
                       "puka nacua"],
            "available": ["josh allen", "waiver back", "jamarr chase", "puka nacua"],
        }
        result = subprocess.run(
            [NODE, "-e", SCRIPT, str(ROOT / "site" / "league-paste.js"),
             str(ROOT / "site" / "lineup-picker.js")],
            input=json.dumps(payload), capture_output=True, text=True, check=True)
        cls.out = json.loads(result.stdout)

    def test_a_copied_yahoo_team_page_finds_every_player_in_page_order(self):
        self.assertEqual(self.out["yahoo_team_page"], [
            "cj stroud", "bijan robinson", "kenneth walker", "jaylen waddle", "jaylen warren",
            "trey mcbride", "tyler bass", "denver broncos", "puka nacua"])

    def test_an_initial_and_last_name_counts_when_only_one_player_fits(self):
        self.assertEqual(self.out["initial_only"], ["jaylen warren"])

    def test_defenses_are_found_by_yahoos_tag_with_team_aliases(self):
        self.assertEqual(self.out["jaguars_tag"], ["jacksonville jaguars"])

    def test_a_bare_nickname_does_not_add_a_defense(self):
        self.assertEqual(self.out["nickname_is_not_enough"], [])

    def test_curly_apostrophes_and_missing_suffixes_still_match(self):
        self.assertEqual(self.out["accents_and_suffixes"], ["jamarr chase", "kenneth walker"])

    def test_names_normalize_like_the_python_pipeline(self):
        import lineup_optimizer as lo  # noqa: E402 -- imported here to keep Node failures readable
        names = ["Kenneth Walker III", "Ja'Marr Chase", "Amon-Ra St. Brown", "José Núñez Jr."]
        self.assertEqual(self.out["normalize"], [lo.normalize_name(n) for n in names])

    def test_the_lineup_is_the_lineup_pages_optimizer_without_out_players(self):
        self.assertEqual(self.out["lineup"]["starters"], self.out["picker"])
        self.assertNotIn("puka nacua", [key for _slot, key in self.out["lineup"]["starters"]])
        # Nacua is out, so only one receiver can play: a WR slot stays empty
        # rather than taking a zero.
        self.assertEqual(self.out["lineup"]["empty"], 1)
        self.assertAlmostEqual(self.out["lineup"]["mean"], 17 + 19.8 + 12 + 9 + 8 + 12 + 9 + 10)

    def test_win_probability_is_symmetric(self):
        a, b, tie = self.out["win"]
        self.assertAlmostEqual(a + b, 1.0, places=4)
        self.assertGreater(a, 0.6)
        self.assertEqual(tie, 0.5)

    def test_adds_raise_the_best_lineup_and_skip_unprojected_players(self):
        adds = {add: (drop, gain) for add, drop, gain in self.out["adds"]}
        self.assertIn("jamarr chase", adds)
        self.assertEqual(adds["jamarr chase"][1], 16)  # fills the empty WR slot
        self.assertEqual(adds["jamarr chase"][0], "puka nacua")  # the out player goes
        self.assertIn("waiver back", adds)
        self.assertNotIn("puka nacua", adds)
        self.assertIn("josh allen", adds)  # 21 > Stroud's 17


if __name__ == "__main__":
    unittest.main()


def yahoo_row(pid, name, tag, owner_html, pct, tooltip=False):
    """One row in the shape of Yahoo's league Players page (names are made up)."""
    weather = ('<span class="tooltip" data-tooltip="<table><tr><td>Rain</td></tr></table>" />'
               if tooltip else "")
    return (
        f'<tr><td class="Alt Ta-start player Bdrend"><div class="ysf-player-name Nowrap Relative Lh-xs">'
        f'<a class="Nowrap name F-link playernote" href="https://sports.yahoo.com/nfl/players/{pid}" '
        f'data-ys-playerid="{pid}" title="{name}">{name}</a>'
        f'<span class="D-b"><span class="Fz-xxs">{tag}</span> </span></div>'
        f'<div class="ysf-player-detail">Sun 1:00 pm{weather}</div></td>'
        f'<td style="min-width: 65px;" class="Ta-start Nowrap Bdrend"><div style="x">{owner_html}</div></td>'
        f'<td class="Ta-end Nowrap"><div >{pct}%</div></td></tr>')


YAHOO_PAGE = (
    '<html><a href="/f1/999/addplayerwatch?mid=4&amp;apid=1">watch</a><table>'
    + yahoo_row(1, "C.J. Stroud", "Hou - QB", '<a href="/f1/999/4">My Squad</a>', 93, tooltip=True)
    + yahoo_row(2, "Josh Allen", "Buf - QB", '<a href="/f1/999/7">Rival &amp; Co</a>', 100)
    + yahoo_row(3, "Waiver Back", "Dal - RB", "W (Dec 2)", 14)
    + yahoo_row(4, "Ja&#39;Marr Chase", "Cin - WR", "FA", 40)
    + yahoo_row(5, "Jacksonville", "Jax - DEF", '<a href="/f1/999/7">Rival &amp; Co</a>', 60)
    + yahoo_row(6, "Nobody Projected", "Sea - WR", "FA", 1)
    + "</table></html>")


def view_source_mhtml(source):
    """What Chrome saves from a view-source tab with Ctrl+S: MHTML, quoted-printable."""
    import html as h
    import quopri
    cells = "".join(f'<tr><td class="line-number" value="{i}"></td><td class="line-content">'
                    f'<span>{h.escape(line)}</span></td></tr>'
                    for i, line in enumerate(source.split("\n"), 1))
    body = quopri.encodestring(f"<html><body><table>{cells}</table></body></html>".encode()).decode()
    return ("From: <Saved by Blink>\nMIME-Version: 1.0\nContent-Type: multipart/related;\n"
            '\ttype="text/html";\n\tboundary="----B----"\n\n\n------B----\nContent-Type: text/html\n'
            "Content-Transfer-Encoding: quoted-printable\n\n" + body + "\n------B------\n")


LIST_SCRIPT = r"""
const P = require(process.argv[1]);
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const index = P.buildIndex(input.rows);
const out = {};
for (const [name, text] of Object.entries(input.pages)) {
  const r = P.yahooPlayers(text, index);
  out[name] = {my: r.myTeamId, teams: r.teams, unmatched: r.unmatched,
               players: r.players.map(p => [p.key, p.team, p.status, p.percentOwned])};
}
const merged = P.mergeLists([P.yahooPlayers(input.pages.plain, index),
  {myTeamId: null, teams: {"9": "Late Team"}, players: [{key: "waiver back", team: "9", status: null}], unmatched: []}]);
out.merged = {my: merged.myTeamId, teams: Object.keys(merged.teams).sort(), waiver: merged.players["waiver back"].team};
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(NODE, "node is not installed")
class YahooPlayerListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = {"rows": ROWS, "pages": {"plain": YAHOO_PAGE, "mhtml": view_source_mhtml(YAHOO_PAGE)}}
        result = subprocess.run([NODE, "-e", LIST_SCRIPT, str(ROOT / "site" / "league-paste.js")],
                                input=json.dumps(payload), capture_output=True, text=True, check=True)
        cls.out = json.loads(result.stdout)

    def test_rows_carry_owner_waivers_free_agents_and_percent_rostered(self):
        self.assertEqual(self.out["plain"]["players"], [
            ["cj stroud", "4", None, 93],
            ["josh allen", "7", None, 100],
            ["waiver back", None, "W (Dec 2)", 14],
            ["jamarr chase", None, "FA", 40],
            ["jacksonville jaguars", "7", None, 60],
        ])

    def test_my_team_and_team_names_come_from_the_page(self):
        self.assertEqual(self.out["plain"]["my"], "4")
        self.assertEqual(self.out["plain"]["teams"], {"4": "My Squad", "7": "Rival & Co"})

    def test_players_the_site_does_not_project_are_reported(self):
        self.assertEqual(self.out["plain"]["unmatched"], ["Nobody Projected"])

    def test_a_saved_view_source_mhtml_reads_the_same(self):
        self.assertEqual(self.out["mhtml"], self.out["plain"])

    def test_later_pages_update_earlier_ones(self):
        self.assertEqual(self.out["merged"], {"my": "4", "teams": ["4", "7", "9"], "waiver": "9"})


def team_row(pid, name, tag, slot, start_pct, ros_pct):
    """One row of a team's own Yahoo page: slot in <tr data-pos>, no owner column."""
    return (f'<tr class="editable" data-pos="{slot}"><td class="pos">{slot}</td>'
            f'<td class="Alt Ta-start player"><div class="ysf-player-name Nowrap">'
            f'<a class="Nowrap name F-link playernote" data-ys-playerid="{pid}">{name}</a>'
            f'<span class="D-b"><span class="Fz-xxs">{tag}</span></span></div></td>'
            f'<td class="Ta-end Nowrap"><div>12.0</div></td>'
            f'<td class="Alt Ta-end Nowrap"><div>{start_pct}%</div></td>'
            f'<td class="Ta-end Nowrap"><div>{ros_pct}%</div></td></tr>')


TEAM_PAGE = (
    '<html><head><title>Test League - My Squad | Fantasy Football | Yahoo! Sports</title>'
    '<link rel="canonical" href="https://football.fantasysports.yahoo.com/f1/999/4"></head>'
    '<ul>'
    '<li><a class="I Navtarget" href="https://football.fantasysports.yahoo.com/f1/999/7/team?week=13">Rival &amp; Co</a></li></ul>'
    '<table>'
    + team_row(1, "C.J. Stroud", "Hou - QB", "QB", 64, 93)
    + team_row(2, "Bijan Robinson", "Atl - RB", "RB", 99, 100)
    + team_row(3, "Kenneth Walker III", "KC - RB", "BN", 70, 95)
    + team_row(4, "Jaylen Warren", "Pit - RB", "RB", 40, 90)
    + team_row(5, "Jaylen Waddle", "Mia - WR", "WR", 80, 91)
    + team_row(6, "Trey McBride", "Ari - TE", "TE", 95, 99)
    + team_row(7, "Tyler Bass", "Buf - K", "K", 50, 60)
    + team_row(8, "Denver", "Den - DEF", "DEF", 70, 94)
    + "</table></html>")

TEAM_SCRIPT = r"""
const P = require(process.argv[1]);
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const index = P.buildIndex(input.rows);
const page = P.yahooPlayers(input.team, index);
const list = P.yahooPlayers(input.list, index);
// The Players page says team 4 owns Stroud; the team page is the whole truth.
const merged = P.mergeLists([{myTeamId: null, teams: {}, players: [
  {key: "josh allen", team: "4"}, {key: "cj stroud", team: "4"}], unmatched: []}, page]);
const rows = page.players.map(p => Object.assign({}, index.byKey[p.key], {slot: p.slot}));
console.log(JSON.stringify({
  my: page.myTeamId, teamPage: page.teamPage, teams: page.teams,
  players: page.players.map(p => [p.key, p.team, p.status, p.slot, p.percentOwned]),
  mergedTeam4: Object.values(merged.players).filter(p => p.team === "4").map(p => p.key).sort(),
  teamPages: merged.teamPages,
  changes: P.lineupChanges(rows, input.rules).map(m => [m.start.key, m.bench && m.bench.key, m.gain]),
  listIsNotATeamPage: list.teamPage,
  leagueTeams: page.leagueTeams,
  oneOfTwo: P.allRostersLoaded(P.mergeLists([page])),
  twoOfTwo: P.allRostersLoaded(P.mergeLists([page, {teamPage: "7", teams: {"7": "Rival & Co"}, players: [], unmatched: []}])),
  noNav: P.allRostersLoaded(P.mergeLists([list])),
}));
"""


@unittest.skipUnless(NODE, "node is not installed")
class YahooTeamPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = {"rows": ROWS, "team": TEAM_PAGE, "list": YAHOO_PAGE, "rules": RULES}
        result = subprocess.run([NODE, "-e", TEAM_SCRIPT, str(ROOT / "site" / "league-paste.js")],
                                input=json.dumps(payload), capture_output=True, text=True, check=True)
        cls.out = json.loads(result.stdout)

    def test_a_team_page_owns_every_row_and_knows_the_set_slot(self):
        self.assertEqual(self.out["teamPage"], "4")
        self.assertEqual(self.out["teams"], {"4": "My Squad"})
        self.assertEqual(self.out["players"][0], ["cj stroud", "4", None, "QB", 93])
        self.assertEqual(self.out["players"][2], ["kenneth walker", "4", None, "BN", 95])
        self.assertEqual(self.out["players"][-1], ["denver broncos", "4", None, "DEF", 94])

    def test_an_editable_team_page_is_my_team(self):
        self.assertEqual(self.out["my"], "4")

    def test_a_team_page_replaces_what_list_pages_said_that_team_owns(self):
        self.assertNotIn("josh allen", self.out["mergedTeam4"])
        self.assertIn("cj stroud", self.out["mergedTeam4"])
        self.assertEqual(self.out["teamPages"], ["4"])

    def test_start_sit_moves_compare_the_set_lineup_with_the_best(self):
        # Walker (12) sits on the bench while Warren (8) starts at RB; the
        # flex is empty in the set lineup, so Walker's move fills it.
        self.assertEqual(self.out["changes"], [["kenneth walker", None, 12.0]])

    def test_the_league_navigation_names_every_team(self):
        self.assertEqual(self.out["leagueTeams"], {"4": "My Squad", "7": "Rival & Co"})

    def test_everyone_else_is_available_only_once_every_roster_is_loaded(self):
        self.assertFalse(self.out["oneOfTwo"])
        self.assertTrue(self.out["twoOfTwo"])
        self.assertFalse(self.out["noNav"])

    def test_the_players_page_is_not_mistaken_for_a_team_page(self):
        self.assertIsNone(self.out["listIsNotATeamPage"])
