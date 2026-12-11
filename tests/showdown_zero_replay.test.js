"use strict";
// tools/replay_zero_rates.js: the fit, the re-zeroing and the scoring.
const assert = require("node:assert/strict");
const { test } = require("node:test");
const path = require("node:path");
const z = require(path.join(__dirname, "../tools/replay_zero_rates.js"));
const w = require(path.join(__dirname, "../site/showdown-worker.js"));

test("re-zeroing keeps the mean and the spread of non-zero scores", () => {
  const player = { name: "R", pos: "RB", team: "A", depth: 3, fp: 4, salary: 10, cv: 1.1, zero: .2 };
  const moved = z.rezero(player, .55);
  assert.equal(moved.fp, 4);
  assert.ok(moved.cv > player.cv);
  assert.ok(Math.abs(z.positiveCv2(moved.cv, .55) - z.positiveCv2(player.cv, .2)) < 1e-12);
  // In the worker: the new zero rate, the same mean, bigger non-zero scores.
  const others = ["QB", "WR", "TE", "DEF"].map((pos, i) => ({ name: pos, pos, team: "B", depth: 1, fp: 10, salary: 10, cv: .5, zero: 0 }));
  const draws = (p) => {
    w.setModel({ players: [p, ...others], latent: Array(10).fill(0), settings: {} });
    w.simulate(40000, 7);
    return w.playerDraws(0);
  };
  const before = draws(player), after = draws(moved);
  const mean = (d) => d.reduce((a, b) => a + b, 0) / d.length;
  const zeros = (d) => d.filter((v) => v === 0).length / d.length;
  assert.ok(Math.abs(zeros(after) - .55) < .01);
  assert.ok(Math.abs(mean(after) - 4) < .15 && Math.abs(mean(before) - 4) < .15);
  const positiveMean = (d) => mean(d.filter((v) => v > 0));
  assert.ok(positiveMean(after) > 1.5 * positiveMean(before));
});

test("rates are fitted by position and capped depth, shrunk toward each player's own rate", () => {
  const rows = [
    ...Array(30).fill(0).map((_, i) => ({ group: "RB 3", zero_model: .1, actual: i < 15 ? 0 : 5 })),
    ...Array(10).fill(0).map(() => ({ group: "WR 5", zero_model: .2, actual: 0 })),
    { group: null, zero_model: 0, actual: 0 },                           // a defense: not fitted
  ];
  const rates = z.fitRates(rows, 30);
  assert.deepEqual(Object.keys(rates), ["RB 3", "WR 5"]);
  assert.equal(rates["RB 3"].actual_zero, .5);
  assert.equal(rates["RB 3"].weight, .5);
  assert.equal(z.groupOf({ pos: "WR", depth: 9 }), "WR 5");
  assert.equal(z.groupOf({ pos: "DEF", depth: 1 }), null);
  const model = { players: [
    { pos: "RB", depth: 3, fp: 3, cv: 1, zero: .1 },
    { pos: "DEF", depth: 1, fp: 6, cv: .6, zero: .01 },
    { pos: "QB", depth: 1, fp: 18, cv: .4, zero: 0 },                      // no fit for this group
  ] };
  const adjusted = z.applyRates(model, rates);
  assert.ok(Math.abs(adjusted.players[0].zero - (.5 * .5 + .5 * .1)) < 1e-12);
  assert.equal(adjusted.players[1], model.players[1]);
  assert.equal(adjusted.players[2], model.players[2]);
  assert.equal(model.players[0].zero, .1);                                 // the archive is not changed
});

test("entries are scored with the Superstar at 1.5x, and unknown outcomes void the game", () => {
  const out = (p) => ({ points: p });
  const outcomes = [out(10), out(8), out(6), out(4), out(2), out(0)];
  const entries = [{ ids: [0, 1, 2, 3, 4], superstar: 0 }, { ids: [1, 2, 3, 4, 5], superstar: 5 }];
  assert.deepEqual(z.scoreEntries(entries, outcomes), { best: 35, top3: 27.5, mean: 27.5 });
  assert.equal(z.scoreEntries(entries, [...outcomes.slice(0, 5), null]), null);
  const players = [{ pos: "QB", depth: 1 }, { pos: "WR", depth: 3 }, { pos: "RB", depth: 1 },
    { pos: "TE", depth: 1 }, { pos: "DEF", depth: 3 }, { pos: "WR", depth: 1 }];
  assert.equal(z.deepShare([{ ids: [0, 2, 3, 4, 5] }, { ids: [0, 1, 2, 3, 4] }], players), .5);
});

test("a production artifact sets each player's rate by depth bucket, deep players share bucket 4", () => {
  const artifact = { zero: { RB: { 1: .01, 2: .1, 3: .48, 4: .62 }, DEF: { 1: .03, 2: .03, 3: .03, 4: .03 } } };
  const model = { players: [
    { pos: "RB", depth: 3, fp: 3, cv: 1.2, zero: .2 }, { pos: "RB", depth: 6, fp: 1, cv: 1.5, zero: .3 },
    { pos: "DEF", depth: 1, fp: 6, cv: .9, zero: .01 }, { pos: "QB", depth: 1, fp: 18, cv: .4, zero: 0 },
  ] };
  const out = z.applyArtifact(model, artifact);
  assert.deepEqual(out.players.map((p) => p.zero), [.48, .62, .03, 0]);
  assert.equal(out.players[3], model.players[3]);                       // no table: unchanged
  assert.ok(Math.abs(z.positiveCv2(out.players[1].cv, .62) - z.positiveCv2(1.5, .3)) < 1e-12);
});

test("the outcome export quotes names that need it and keeps the builder's columns", () => {
  const { csv, COLUMNS } = require(path.join(__dirname, "../tools/export_as_entered_outcomes.js"));
  for (const c of ["game_id", "kickoff_utc", "position", "depth", "projected_fp", "actual_yahoo_fp", "cohort"]) {
    assert.ok(COLUMNS.includes(c), c);
  }
  const text = csv([{ game_id: "g", kickoff_utc: "t", player: 'A "B", Jr.', position: "WR", depth: 4,
    projected_fp: 2, actual_yahoo_fp: 0, outcome_kind: "played_no_stat", cohort: "earlier" }]);
  assert.equal(text.split("\n")[1], 'g,t,"A ""B"", Jr.",WR,4,2,0,played_no_stat,earlier');
});
