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

// HOM is a 3.5 point favourite. Kalshi sells both sides of -3.5 and -6.5.
function game(extra = {}) {
  return {
    home: "HOM", away: "AWY", line: 3.5, home_odds: -110, away_odds: -110, odds_listed: true,
    kickoff_utc: new Date(Date.now() + 864e5).toISOString(),
    ladder: [[3.5, 0.5, 0, 0.5], [6.5, 0.4, 0, 0.6]],
    kalshi: [[3.5, 0.51, 0.5], [6.5, 0.4, null]],
    same_line: { games: 400, covered: [[3.5, 240], [6.5, 160]] },
    margins: [{ side: "home", from: 7, to: 14, price: 0.2, past: 100, chance: 0.22 }],
    recent_wp: { home: 0.55, away: 0.63 }, recent_ats: { home: 1, away: -1 },
    ...extra,
  };
}

async function show(games, { week = 17, method = {} } = {}) {
  const nodes = {};
  const el = (id) => (nodes[id] ||= { style: {}, addEventListener() {}, textContent: "", innerHTML: "" });
  const payload = {
    schema: 3, season: 2026, week, generated_utc: new Date().toISOString(), games, cover_history: [],
    method: { first_season: 2001, fit_from: 2015, error_points: 4, weight: { used: 0, games: 10 }, key_numbers: [{ margin: 3, share: 0.15 }], ...method },
  };
  vm.runInNewContext(script, {
    document: { getElementById: el, documentElement: { getAttribute() {}, setAttribute() {} } },
    localStorage: { getItem() {}, setItem() {} }, window: {},
    fetch: async () => ({ ok: true, json: async () => payload }),
  });
  await flush();
  return Object.fromEntries(Object.entries(nodes).map(([id, n]) => [id, n.innerHTML || n.textContent]));
}

test("the gap is the page's chance minus the cost, with past covers beside it", async () => {
  const page = await show([game()]);
  // 50% chance; 51c plus a 1.7c fee. Past covers of 60% would have made it +7.3.
  assert.match(page["compare-games"], /50\.0%<small>past 60%<\/small><small>240 of 400<\/small>/);
  assert.match(page["compare-games"], /52\.7¢<small>price 51¢<\/small><small>gap −2\.7<\/small>/);
  assert.match(page["compare-games"], /HOM chance/);
  // Ranges too: 22% chance against 20c plus a 1.1c fee.
  assert.match(page["compare-games"], /22\.0%<small>past 25%<\/small>.*?price 20¢ · gap \+0\.9/);
});

test("the answer counts every price and past covers alone never clear the bar", async () => {
  const page = await show([game(), game()]);
  assert.equal(page.answer, "<b>0 of 6 prices clear the bar.</b>");      // AWY +6.5 has no price
  assert.doesNotMatch(page["compare-games"], /num value/);
});

test("a price that clears the bar is green and named in the answer", async () => {
  const cheap = { kalshi: [[3.5, 0.4, 0.62]] };
  const page = await show([game(), game(cheap)]);
  assert.equal(page.answer, "<b>1 of 5 prices clears the bar:</b> HOM −3.5 at 40¢.");
  assert.equal(page["compare-games"].match(/num value/g).length, 2);     // its chance and its cost
  // The same price without past covers behind it, or with too few games, does not.
  for (const same_line of [{ games: 400, covered: [[3.5, 180]] }, { games: 30, covered: [[3.5, 24]] }])
    assert.match((await show([game({ ...cheap, same_line })])).answer, /^<b>0 of 2/);
});

test("playoff weeks are named and in-game win probability is not called a forecast", async () => {
  const page = await show([game()], { week: 19 });
  assert.match(page["status-text"], /Wild card round, 2026/);
  assert.match((await show([game()]))["status-text"], /Week 17, 2026/);
  assert.match(page["compare-games"], /Avg in-game win prob\. HOM 55% · AWY 63%/);
});

test("a snapshot from before this version still loads", async () => {
  const page = await show([game({ margins: [{ side: "home", from: 7, to: 14, price: 0.2, past: 100 }] })], { method: { fit_from: undefined } });
  assert.match(page["key-note"], /^Since 2001, 15\.0% were decided by 3/);
  assert.match(page["compare-games"], /—<small>past 25%<\/small>.*?price 20¢<\/small>/);
});
