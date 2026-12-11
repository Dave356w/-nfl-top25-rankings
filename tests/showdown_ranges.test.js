"use strict";
// Grader helpers for tools/grade_showdown_ranges.js.
const assert = require("node:assert/strict");
const { test } = require("node:test");
const path = require("node:path");
const g = require(path.join(__dirname, "../tools/grade_showdown_ranges.js"));
const w = require(path.join(__dirname, "../site/showdown-worker.js"));

test("randomised PIT is uniform for a calibrated forecast with a point mass at zero", () => {
  const random = g.rng(1);
  const draw = () => (random() < .3 ? 0 : 1 + 10 * random());
  const forecast = Float64Array.from({ length: 4000 }, draw).sort();
  const pits = Array.from({ length: 20000 }, () => g.pit(forecast, draw(), random()));
  const deciles = Array(10).fill(0);
  for (const p of pits) deciles[Math.min(9, Math.floor(p * 10))]++;
  for (const count of deciles) assert.ok(Math.abs(count / pits.length - .1) < .012, String(count));
});

test("CRPS matches the closed form for a two-point forecast and rewards sharpness", () => {
  // X uniform on {0, 2}, y = 0: E|X-y| = 1, E|X-X'| = 1, CRPS = .5
  assert.equal(g.crps(Float64Array.from([0, 2]), 0), .5);
  assert.equal(g.crps(Float64Array.from([3, 3, 3]), 3), 0);
  assert.ok(g.crps(Float64Array.from([4, 5, 6]), 5) < g.crps(Float64Array.from([0, 5, 10]), 5));
});

test("shuffling keeps a player's draws and breaks dependence", () => {
  const a = Float64Array.from({ length: 5000 }, (_, i) => i);
  const b = g.shuffled(a, g.rng(9));
  assert.deepEqual([...b].sort((x, y) => x - y), [...a]);
  let same = 0;
  for (let i = 0; i < a.length; i++) if (a[i] === b[i]) same++;
  assert.ok(same < 10);
});

test("game-clustered intervals widen when rows within a game move together", () => {
  const random = g.rng(4);
  const rows = (clustered) => Array.from({ length: 40 }, (_, game) => {
    const shared = random() < .5;
    return Array.from({ length: 10 }, () => ({ game, hit: clustered ? shared : random() < .5 }));
  }).flat();
  const width = (r) => { const [lo, hi] = g.clusterInterval(r, (s) => s.filter((x) => x.hit).length / s.length); return hi - lo; };
  assert.ok(width(rows(true)) > 2 * width(rows(false)));
  assert.equal(g.clusterInterval([{ game: 1 }], () => 1), null);  // one game: no interval
});

test("an outcome is a stat row, a recovered stat row, a played zero, a non-player or unknown", () => {
  const actuals = new Map([["G/a", { points: 7, time: 5 }]]);
  const part = new Map([
    ["G/b", { snaps: 30, statFp: 4.5 }], ["G/c", { snaps: 12, statFp: null }],
    ["G/d", { snaps: 0, statFp: null }], ["H/e", { snaps: 0, statFp: null }],
  ]);
  const games = new Set(["G"]);
  const kind = (k, game = "G") => g.outcomeFor(k, actuals, part, games, game);
  assert.deepEqual(kind("G/a"), { points: 7, time: 5, kind: "stat_row" });
  assert.deepEqual(kind("G/b"), { points: 4.5, time: null, kind: "stat_row_recovered" });
  assert.equal(kind("G/c").kind, "played_no_stat");
  assert.equal(kind("G/c").points, 0);
  assert.equal(kind("G/d").kind, "did_not_play");
  assert.equal(kind("H/e", "H"), null);                 // game not settled: unknown
  assert.equal(kind("G/zz"), null);                     // no record at all: unknown
});

test("the naive portfolio is the highest-projected legal pairs, best first", () => {
  const players = [["QB", 20, 30], ["RB", 15, 25], ["WR", 12, 20], ["WR", 8, 15], ["TE", 6, 10], ["DEF", 5, 10]]
    .map(([pos, fp, salary], i) => ({ name: `P${i}`, pos, team: i % 2 ? "B" : "A", fp, salary, cv: .5 }));
  const model = { players, latent: Array(15).fill(0), salary_cap: 200, settings: { simulations: 100, random_seed: 1 } };
  w.setModel(model);
  const naive = g.naivePortfolio(model, 3);
  const value = (e) => e.ids.reduce((s, i) => s + players[i].fp, 0) + .5 * players[e.superstar].fp;
  assert.equal(naive.length, 3);
  assert.deepEqual(naive.map((e) => e.superstar), [0, 0, 1]);
  assert.ok(value(naive[0]) >= value(naive[1]) && value(naive[1]) >= value(naive[2]));
  assert.ok(!naive[0].ids.includes(5));                  // the lowest-projected player sits
});
