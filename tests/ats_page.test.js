/* Run the shipped spread pricing page's script against a made-up snapshot.
 *
 * The script runs in a VM with a minimal fake DOM: every element is a plain
 * object keyed by id, and the one fetch returns the payload under test.
 */
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const html = fs.readFileSync(path.join(__dirname, "..", "site", "ats.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const flush = () => new Promise(setImmediate);

// HOM is a 3.5 point favourite. Each ladder row is [home line, HOM covers, push, AWY covers].
const LADDER = [[-6.5, 0.82, 0, 0.18], [-3.5, 0.74, 0, 0.26], [-1.5, 0.695, 0, 0.305], [1.5, 0.6, 0, 0.4], [3.5, 0.5, 0, 0.5],
  [6.5, 0.4, 0, 0.6], [9.5, 0.28, 0, 0.72], [13.5, 0.15, 0, 0.85]];
// Kalshi's prices at each line for HOM and for AWY; AWY has no seller at -6.5 or 9.5.
const KALSHI = [[-6.5, 0.83, null], [-3.5, 0.75, 0.27], [-1.5, 0.7, 0.32], [1.5, 0.61, 0.41], [3.5, 0.51, 0.49], [6.5, 0.41, 0.61], [9.5, 0.3, null], [13.5, 0.17, 0.86]];
const PAST = [[-3.5, 300], [-1.5, 280], [1.5, 250], [3.5, 240], [6.5, 160], [9.5, 100]];
const MARGINS = [
  { side: "home", from: 1, to: 6, price: 0.23, past: 90, chance: 0.22 }, { side: "home", from: 7, to: 14, price: 0.25, past: 100, chance: 0.24 },
  { side: "home", from: 15, to: null, price: 0.15, past: 60, chance: 0.14 }, { side: "away", from: 1, to: 6, price: 0.2, past: 70, chance: 0.19 }];
const CALIBRATION = { first_season: 2017, guide: { games: 2621, checks: {
  "60%": { said: 0.65, happened: 0.654 }, "70%": { said: 0.75, happened: 0.755 }, "80%": { said: 0.845, happened: 0.848 },
  "likeliest margin": { said: 0.27, happened: 0.282 }, "middle half": { said: 0.53, happened: 0.53 } } } };

function game(extra = {}) {
  return {
    home: "HOM", away: "AWY", line: 3.5, home_odds: -110, away_odds: -110, odds_listed: true,
    kickoff_utc: new Date(Date.now() + 864e5).toISOString(), middle: [-4, 12],
    ladder: LADDER, kalshi: KALSHI, same_line: { games: 400, covered: PAST }, margins: MARGINS,
    recent_wp: { home: 0.55, away: 0.63 }, recent_ats: { home: 1, away: -1 },
    ...extra,
  };
}

async function open(games, { week = 17, method = {}, calibration = CALIBRATION, stored = {} } = {}) {
  const nodes = {};
  const el = (id) => (nodes[id] ||= {
    style: {}, attributes: {}, handlers: {}, textContent: "", innerHTML: "",
    addEventListener(type, fn) { this.handlers[type] = fn; },
    setAttribute(name, value) { this.attributes[name] = value; },
  });
  const payload = {
    schema: 3, season: 2026, week, generated_utc: new Date().toISOString(), games, cover_history: [], calibration,
    method: { first_season: 2001, fit_from: 2015, error_points: 4, weight: { used: 0, games: 10 }, key_numbers: [{ margin: 3, share: 0.15 }], ...method },
  };
  vm.runInNewContext(script, {
    document: { getElementById: el, documentElement: { getAttribute() {}, setAttribute() {} } },
    localStorage: { getItem: (k) => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; } }, window: {},
    fetch: async () => ({ ok: true, json: async () => payload }),
  });
  await flush();
  const text = (id) => el(id).innerHTML || el(id).textContent;
  // A tap on something inside a container: `closest` finds the element given here.
  const tap = (id, attributes) => el(id).handlers.click({ target: { closest: () => ({ getAttribute: (name) => attributes[name] }) } });
  return { text, tap, el, stored };
}
const cells = (row) => [...row.matchAll(/<td[^>]*>(.*?)<\/td>/g)].map((m) => m[1].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim());

test("each side gets the line on sale that reaches the chosen chance with the fewest points", async () => {
  const page = await open([game()]);
  // 69.5% reads as 70%. AWY +9.5 is 72% but nobody sells it, so AWY needs +13.5.
  assert.deepEqual(cells(page.text("guide-rows")), ["AWY @ HOM HOM −3.5", "HOM +1.5 70% · 71.5¢", "AWY +13.5 85% · 86.8¢", "HOM by 7–14 24% · 26.3¢"]);
  assert.equal(page.text("sure-0"), "Covers 70%+: <b>HOM +1.5</b> or <b>AWY +13.5</b>");
  assert.match(page.text("guide-note"), /^Tested on 2,621 games since 2017: lines given 70 to 80% covered 75\.5% of the time, and the likeliest margin hit 28\.2%\.$/);
});

test("changing how sure to be redraws the lines and is remembered", async () => {
  const page = await open([game()]);
  page.tap("levels", { "data-level": "60" });
  assert.deepEqual(cells(page.text("guide-rows")).slice(1, 3), ["HOM −1.5 60% · 62.7¢", "AWY +6.5 60% · 62.7¢"]);
  assert.match(page.text("guide-note"), /lines given 60 to 70% covered 65\.4%/);
  assert.deepEqual(["level-60", "level-70"].map((id) => page.el(id).attributes["aria-pressed"]), ["true", "false"]);
  page.tap("levels", { "data-level": "80" });
  assert.deepEqual(cells(page.text("guide-rows")).slice(1, 3), ["HOM +6.5 82% · 84¢", "AWY +13.5 85% · 86.8¢"]);
  const again = await open([game()], { stored: page.stored });
  assert.equal(again.text("sure-0"), "Covers 80%+: <b>HOM +6.5</b> or <b>AWY +13.5</b>");
  assert.match((await open([game({ kalshi: [[3.5, 0.51, 0.5]] })])).text("guide-rows"), /<td>—<small>none on sale<\/small><\/td>/);
});

test("a game's card shows likely covers, the middle half and the best price separately", async () => {
  const page = await open([game()]);
  const card = page.text("compare-games");
  assert.match(card, /Half of results: <b>AWY by 4<\/b> to <b>HOM by 12<\/b>/);
  assert.match(card, /Best price: <b>AWY \+3\.5<\/b> at 49¢ · 50% · gap −0\.7/);
  assert.match(card, /HOM by 7 to 14<\/b><small>likeliest<\/small>/);
  assert.equal(card.match(/likeliest/g).length, 1);
  // An away favourite reads from its worst result to its best.
  const away = game({ line: -3.5, middle: [-12, 4], ladder: LADDER.map(([l, h, p, a]) => [-l, a, p, h]), kalshi: KALSHI.map(([l, h, a]) => [-l, a, h]) });
  assert.match((await open([away])).text("compare-games"), /Half of results: <b>HOM by 4<\/b> to <b>AWY by 12<\/b>/);
  page.tap("guide-rows", { "data-open": "game-0" });
  assert.equal(page.el("game-0").open, true);
});

test("the gap is the page's chance minus the cost, with past covers beside it", async () => {
  const card = (await open([game()])).text("compare-games");
  // 50% chance; 51c plus a 1.7c fee. Past covers of 60% would have made it +7.3.
  assert.match(card, /50\.0%<small>past 60%<\/small><small>240 of 400<\/small>/);
  assert.match(card, /52\.7¢<small>price 51¢<\/small><small>gap −2\.7<\/small>/);
  assert.match(card, /HOM chance/);
  // Ranges too: 24% chance against 25c plus a 1.3c fee.
  assert.match(card, /24\.0%<small>past 25%<\/small>.*?price 25¢ · gap −2\.3/);
  assert.match(card, /Avg in-game win prob\. HOM 55% · AWY 63%/);
});

test("the answer counts prices near the spread and names the biggest gap's size", async () => {
  const page = await open([game(), game()]);
  // Within 7 points: -1.5, 1.5, 3.5, 6.5 both ways, -3.5 both ways and HOM -9.5 alone.
  assert.equal(page.text("answer"), "<b>0 of 22 prices clear the bar.</b> The biggest gap is −0.7.");
  assert.doesNotMatch(page.text("compare-games"), /num value/);
});

test("green needs a gap of 4, whatever past covers say", async () => {
  const cheap = { kalshi: [[3.5, 0.44, 0.58]] };                          // 50% for 45.7c
  for (const same_line of [{ games: 400, covered: [[3.5, 240]] }, { games: 400, covered: [[3.5, 100]] }, { games: 3, covered: [[3.5, 0]] }]) {
    const page = await open([game({ ...cheap, same_line })]);
    assert.equal(page.text("answer"), "<b>1 of 2 prices clears the bar:</b> HOM −3.5 at 44¢.");
    assert.equal(page.text("compare-games").match(/num value/g).length, 2);     // its chance and its cost
  }
  const close = await open([game({ kalshi: [[3.5, 0.45, 0.57]] })]);           // 50% for 46.7c
  assert.equal(close.text("answer"), "<b>0 of 2 prices clear the bar.</b> The biggest gap is +3.3.");
});

test("playoff weeks are named", async () => {
  assert.match((await open([game()], { week: 19 })).text("status-text"), /Wild card round, 2026/);
  assert.match((await open([game()])).text("status-text"), /Week 17, 2026/);
});

test("a snapshot from before this version still loads", async () => {
  const old = game({ middle: undefined, ladder: LADDER.slice(1, 7), margins: [{ side: "home", from: 7, to: 14, price: 0.2, past: 100 }] });
  const page = await open([old], { method: { fit_from: undefined }, calibration: { first_season: 2017 } });
  assert.match(page.text("key-note"), /^Since 2001, 15\.0% were decided by 3/);
  assert.deepEqual(cells(page.text("guide-rows")).slice(1), ["HOM +1.5 70% · 71.5¢", "— none on sale", "—"]);
  assert.equal(page.text("guide-note"), "");
  assert.match(page.text("compare-games"), /—<small>past 25%<\/small>.*?price 20¢<\/small>/);
  assert.doesNotMatch(page.text("compare-games"), /Half of results|undefined|NaN/);
});
