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
