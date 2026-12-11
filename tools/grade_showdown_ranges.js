// Run from the repository root: node tools/grade_showdown_ranges.js > ranges.json
//
// Grades frozen pre-kickoff Showdown models against what happened. Three
// questions, all on the same frozen games:
//
//  1. Ranges. Are the simulated player and lineup distributions calibrated?
//     Players are graded in three populations, because a player with no
//     nflverse stat row is not "missing" to a Showdown entry: he scored zero.
//       stat_rows   players in model/actual_results_2026.csv (the original
//                   replay's population)
//       as_entered  every player in the frozen pool whose outcome is known:
//                   a stat row the actuals file missed (its Yahoo-to-nflverse
//                   ID bridge drops many players) is recovered by name; no
//                   stat row but a snap is a played zero; no snap means he
//                   did not play, which also scores zero in an entry
//       played      as_entered minus the players who did not play
//     model/participation_2026.csv (tools/build_participation.py) supplies the
//     snap counts. Without it only stat_rows can be graded.
//  2. Correlation. The same lineups are scored twice: with the model's joint
//     draws, and with each player's draws shuffled independently. Each player's
//     scoring distribution is identical in both; only the dependence differs.
//  3. The objective. Each published tournament portfolio is compared with the
//     naive alternative of entering the same number of highest-projected
//     (lineup, Superstar) pairs, on the actual scores.
//
// Every interval is a bootstrap over whole games: entries and players in one
// game share an outcome, so the game is the unit of evidence.
"use strict";
const fs = require("node:fs");
const zlib = require("node:zlib");
const worker = require("../site/showdown-worker.js");

const ARCHIVE = "site/data/projection_archive";
const RESAMPLES = 2000;
const SEED = 356;
const THREE_SOURCE = /^Sleeper \+ ESPN \+ CBS/;

/* ---------- pure helpers (exported for tests) ---------- */

function rng(seed) {                                   // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function lowerBound(sorted, x) { let lo = 0, hi = sorted.length; while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < x) lo = m + 1; else hi = m; } return lo; }
function upperBound(sorted, x) { let lo = 0, hi = sorted.length; while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] <= x) lo = m + 1; else hi = m; } return lo; }

// Randomised PIT: uniform on [F(y-), F(y)], so a point mass at zero still
// gives a uniform PIT when the forecast is calibrated.
function pit(sorted, y, u) {
  const below = lowerBound(sorted, y) / sorted.length;
  const atMost = upperBound(sorted, y) / sorted.length;
  return below + u * (atMost - below);
}

// CRPS of the empirical draw distribution: E|X-y| - E|X-X'|/2. Lower is better.
function crps(sorted, y) {
  const m = sorted.length;
  let absolute = 0, spread = 0;
  for (let i = 0; i < m; i++) {
    absolute += Math.abs(sorted[i] - y);
    spread += (2 * (i + 1) - m - 1) * sorted[i];
  }
  return absolute / m - spread / (m * m);
}

function shuffled(values, random) {
  const out = Float64Array.from(values);
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    const t = out[i]; out[i] = out[j]; out[j] = t;
  }
  return out;
}

// Percentile interval of `statistic(rows)` with whole games resampled.
function clusterInterval(rows, statistic, {resamples = RESAMPLES, seed = SEED} = {}) {
  const byGame = new Map();
  for (const row of rows) {
    if (!byGame.has(row.game)) byGame.set(row.game, []);
    byGame.get(row.game).push(row);
  }
  const games = [...byGame.values()];
  if (games.length < 2) return null;
  const random = rng(seed), values = [];
  for (let r = 0; r < resamples; r++) {
    const sample = [];
    for (let g = 0; g < games.length; g++) sample.push(...games[Math.floor(random() * games.length)]);
    const value = statistic(sample);
    if (Number.isFinite(value)) values.push(value);
  }
  values.sort((a, b) => a - b);
  const at = (q) => values[Math.min(values.length - 1, Math.floor(q * values.length))];
  return [at(.025), at(.975)];
}

const mean = (rows, f) => rows.reduce((s, r) => s + f(r), 0) / rows.length;

function summary(rows, {intervals = true} = {}) {
  if (!rows.length) return {n: 0};
  const out = {
    n: rows.length, games: new Set(rows.map((r) => r.game)).size,
    mae: mean(rows, (r) => Math.abs(r.projection - r.actual)),
    bias: mean(rows, (r) => r.projection - r.actual),
    zero: mean(rows, (r) => r.actual === 0),
    simulated_zero: mean(rows, (r) => r.zero_probability),
    below_p25: mean(rows, (r) => r.actual < r.p25),
    equal_p25: mean(rows, (r) => r.actual === r.p25),
    below_p90: mean(rows, (r) => r.actual < r.p90),
    above_p90: mean(rows, (r) => r.actual > r.p90),
    within: mean(rows, (r) => r.p25 <= r.actual && r.actual <= r.p90),
    crps: mean(rows, (r) => r.crps),
    pit_mean: mean(rows, (r) => r.pit),
    pit_variance: mean(rows, (r) => (r.pit - .5) ** 2),
    pit_deciles: Array.from({length: 10}, (_, d) =>
      mean(rows, (r) => Math.min(9, Math.floor(r.pit * 10)) === d)),
  };
  if (intervals) {
    out.ci = {
      zero_gap: clusterInterval(rows, (s) => mean(s, (r) => (r.actual === 0) - r.zero_probability)),
      within: clusterInterval(rows, (s) => mean(s, (r) => r.p25 <= r.actual && r.actual <= r.p90)),
      above_p90: clusterInterval(rows, (s) => mean(s, (r) => r.actual > r.p90)),
      bias: clusterInterval(rows, (s) => mean(s, (r) => r.projection - r.actual)),
    };
  }
  return out;
}

function grade(draws, actual, projection, u) {
  let zeros = 0;
  for (const value of draws) if (value === 0) zeros++;
  const sorted = Float64Array.from(draws).sort();
  return {actual, projection, p25: sorted[worker.quantileIndex(.25)], p90: sorted[worker.quantileIndex(.90)],
    zero_probability: zeros / sorted.length, pit: pit(sorted, actual, u), crps: crps(sorted, actual)};
}

function groupBy(rows, key) {
  const grouped = new Map();
  for (const row of rows) {
    const k = key(row);
    if (!grouped.has(k)) grouped.set(k, []);
    grouped.get(k).push(row);
  }
  return Object.fromEntries([...grouped].sort(([a], [b]) => String(a).localeCompare(String(b), "en", {numeric: true}))
    .map(([k, v]) => [k, summary(v)]));
}

// The naive alternative: the N highest-projected legal (lineup, Superstar) pairs.
function naivePortfolio(model, count) {
  const options = worker.engineOptions({contest: "h2h", entries: count, salaryCap: model.salary_cap});
  const all = Int32Array.from(model.players, (_, i) => i);
  const pairs = worker.allPairs(worker.enumerate(all, options));
  const order = Array.from(pairs.expected, (_, c) => c)
    .sort((a, b) => pairs.expected[b] - pairs.expected[a] || a - b).slice(0, count);
  return order.map((c) => ({ids: Array.from(pairs.ids.subarray(c * 5, c * 5 + 5)), superstar: pairs.superstars[c]}));
}

/* ---------- inputs ---------- */

function loadActuals(path = "model/actual_results_2026.csv") {
  const actuals = new Map(), games = new Set();
  const rows = fs.readFileSync(path, "utf8").trim().split(/\r?\n/);
  if (rows.shift() !== "game_id,player_key,actual_fp,realized_at_utc") throw Error("Unexpected outcome columns");
  for (const line of rows) {
    const [game, player, points, time] = line.split(",");
    const key = game + "/" + player;
    if (actuals.has(key) || !points || !Number.isFinite(Number(points))) throw Error("Invalid outcome " + key);
    actuals.set(key, {points: Number(points), time: Date.parse(time)});
    games.add(game);
  }
  return {actuals, games};
}

function loadParticipation(path = "model/participation_2026.csv") {
  const participation = new Map();
  if (!fs.existsSync(path)) return participation;
  const rows = fs.readFileSync(path, "utf8").trim().split(/\r?\n/);
  if (rows.shift() !== "game_id,player_key,nflverse_game_id,snaps,offense_snaps,roster_status,stat_fp") {
    throw Error("Unexpected participation columns");
  }
  for (const line of rows) {
    const [game, player, , snaps, offense, status, statFp] = line.split(",");
    participation.set(game + "/" + player, {snaps: Number(snaps), offense: Number(offense), status,
      statFp: statFp === "" ? null : Number(statFp)});
  }
  return participation;
}

// A player's realised Showdown score, and how it is known.
function outcomeFor(key, actuals, participation, games, game) {
  const stat = actuals.get(key);
  if (stat) return {points: stat.points, time: stat.time, kind: "stat_row"};
  const seen = participation.get(key);
  if (!seen || !games.has(game)) return null;
  // A stat row the actuals file missed because the Yahoo ID did not bridge.
  if (Number.isFinite(seen.statFp)) return {points: seen.statFp, time: null, kind: "stat_row_recovered"};
  return {points: 0, time: null, kind: seen.snaps > 0 ? "played_no_stat" : "did_not_play"};
}

/* ---------- replay ---------- */

// The latest eligible pre-kickoff model per game, and the latest one with a
// published portfolio. Capture, snapshot and generation times precede kickoff.
function frozenRecords() {
  const excluded = JSON.parse(fs.readFileSync(ARCHIVE + "/excluded_snapshots.json")).excluded;
  const {actuals, games} = loadActuals();
  const participation = loadParticipation();

  const latest = new Map(), published = new Map();
  const files = fs.readdirSync(ARCHIVE + "/snapshots").filter((f) => f.endsWith(".json.gz")).sort();
  for (const file of files) {
    const snapshot = JSON.parse(zlib.gunzipSync(fs.readFileSync(ARCHIVE + "/snapshots/" + file)));
    if (Object.hasOwn(excluded, snapshot.snapshot_id)) continue;
    for (const model of snapshot.showdown_models || []) {
      const game = model.game_id;
      if (!games.has(game)) continue;
      const time = Math.max(...[snapshot.snapshot_id, snapshot.captured_utc, model.generated_utc].map(Date.parse));
      if (!(time < Date.parse(model.kickoff_utc))) continue;
      const predictions = snapshot.predictions.filter((row) => row.game_id === game);
      const record = {file, model, time, predictions};
      if (time > (latest.get(game)?.time ?? -Infinity)) latest.set(game, record);
      if (model.reference?.portfolio?.length && time > (published.get(game)?.time ?? -Infinity)) published.set(game, record);
    }
  }
  return {actuals, games, participation, latest, published, files};
}

// Each model player's realised outcome (null when unknown), joined by exact
// archived identity.
function modelOutcomes(record, game, {actuals, participation, games}) {
  const {model, predictions} = record;
  return model.players.map((p) => {
    const matches = predictions.filter((r) => r.player === p.name && r.team === p.team &&
      r.position === p.pos && r.salary === p.salary);
    if (matches.length > 1) throw Error("Ambiguous archived identity: " + p.name);
    const row = matches[0];
    const outcome = row && row.source !== "manual override" &&
      outcomeFor(game + "/" + row.player_key, actuals, participation, games, game);
    if (!outcome) return null;
    if (outcome.time !== null && !(outcome.time > Date.parse(model.kickoff_utc))) throw Error("Invalid settlement: " + game);
    return outcome;
  });
}

function run() {
  const frozen = frozenRecords();
  const {games, participation, latest, published, files} = frozen;
  const random = rng(SEED);
  const players = [], lineups = [], baseline = [];
  const omissions = {players: 0, lineups: 0, baseline_games: 0};
  for (const [game, playerRecord] of latest) {
    const lineupRecord = published.get(game);
    for (const record of new Set([playerRecord, lineupRecord].filter(Boolean))) {
      const {model, predictions, file} = record;
      const count = model.settings.simulations;
      worker.setModel(model);
      worker.simulate(count, model.settings.random_seed);
      const draws = model.players.map((_, i) => worker.playerDraws(i));
      const outcomes = modelOutcomes(record, game, frozen).map((outcome, index) => {
        const p = model.players[index];
        if (!outcome) {
          if (record === playerRecord) omissions.players++;
          return null;
        }
        if (record === playerRecord) {
          players.push({game, file, name: p.name, position: p.pos, depth: p.depth, kind: outcome.kind,
            cohort: THREE_SOURCE.test(p.source || "") ? "three_source" : "earlier",
            ...grade(draws[index], outcome.points, p.fp, random())});
        }
        return outcome;
      });
      if (record !== lineupRecord) continue;

      // Independent draws: each player's own draws, shuffled, so marginals are unchanged.
      const independent = draws.map((d, i) => shuffled(d, rng(SEED + 7919 * (i + 1))));
      const lineupDraws = (source, ids, superstar) => {
        const out = new Float64Array(count);
        for (let s = 0; s < count; s++) {
          let v = 0.5 * source[superstar][s];
          for (const i of ids) v += source[i][s];
          out[s] = v;
        }
        return out;
      };
      const weighted = (values, ids, superstar) => ids.reduce((s, i) => s + values[i], 0) + .5 * values[superstar];
      const actualOf = (entry) => entry.ids.some((i) => outcomes[i] == null) ? null
        : weighted(outcomes.map((o) => o && o.points), entry.ids, entry.superstar);
      const seen = new Set(), portfolio = [];
      for (const {ids, superstar} of model.reference.portfolio) {
        if (ids.length !== 5 || new Set(ids).size !== 5 || !ids.includes(superstar) ||
            ids.some((i) => !Number.isInteger(i) || i < 0 || i >= outcomes.length)) throw Error("Invalid archived roster");
        const key = [...ids].sort((a, b) => a - b).join(",") + "*" + superstar;
        if (seen.has(key)) continue;
        seen.add(key);
        portfolio.push({ids, superstar});
        const actual = actualOf({ids, superstar});
        if (actual === null) { omissions.lineups++; continue; }
        const members = ids.map((i) => outcomes[i]);
        const u = random();
        const fp = model.players.map((p) => p.fp);
        lineups.push({game, file, members: ids.map((i) => model.players[i].name),
          superstar: model.players[superstar].name,
          stat_rows_only: members.every((o) => o.kind === "stat_row"),
          cohort: ids.every((i) => model.players[i].pos === "DEF" || THREE_SOURCE.test(model.players[i].source || ""))
            ? "three_source" : "earlier",
          ...grade(lineupDraws(draws, ids, superstar), actual, weighted(fp, ids, superstar), u),
          independent: grade(lineupDraws(independent, ids, superstar), actual, weighted(fp, ids, superstar), u)});
      }

      // Objective: published portfolio vs the naive top-N, on actual scores.
      if (!(model.salary_cap > 0)) { omissions.baseline_games++; continue; }
      const naive = naivePortfolio(model, portfolio.length);
      const solverScores = portfolio.map(actualOf), naiveScores = naive.map(actualOf);
      if (solverScores.some((v) => v === null) || naiveScores.some((v) => v === null)) {
        omissions.baseline_games++;
        continue;
      }
      const keyOf = (e) => [...e.ids].sort((a, b) => a - b).join(",") + "*" + e.superstar;
      const naiveKeys = new Set(naive.map(keyOf));
      const top3 = (v) => [...v].sort((a, b) => b - a).slice(0, 3).reduce((s, x) => s + x, 0) / Math.min(3, v.length);
      const simBest = (entries) => {
        const best = new Float64Array(count).fill(-Infinity);
        for (const e of entries) {
          const d = lineupDraws(draws, e.ids, e.superstar);
          for (let s = 0; s < count; s++) if (d[s] > best[s]) best[s] = d[s];
        }
        return best.reduce((a, b) => a + b, 0) / count;
      };
      baseline.push({game, file, entries: portfolio.length,
        shared_entries: portfolio.filter((e) => naiveKeys.has(keyOf(e))).length,
        solver_best: Math.max(...solverScores), naive_best: Math.max(...naiveScores),
        solver_top3: top3(solverScores), naive_top3: top3(naiveScores),
        solver_mean: solverScores.reduce((a, b) => a + b, 0) / solverScores.length,
        naive_mean: naiveScores.reduce((a, b) => a + b, 0) / naiveScores.length,
        solver_sim_best: simBest(portfolio), naive_sim_best: simBest(naive)});
    }
  }

  const asEntered = players;
  const played = players.filter((r) => r.kind !== "did_not_play");
  const statRows = players.filter((r) => r.kind === "stat_row");
  const recovered = players.filter((r) => r.kind === "stat_row_recovered");
  const kinds = {};
  for (const r of players) kinds[r.kind] = (kinds[r.kind] || 0) + 1;

  const ab = (rows) => {
    if (!rows.length) return {n: 0};
    const ind = rows.map((r) => ({...r.independent, game: r.game}));
    return {
      n: rows.length, games: new Set(rows.map((r) => r.game)).size,
      correlated: summary(rows, {intervals: false}), independent: summary(ind, {intervals: false}),
      crps_difference: mean(rows, (r) => r.crps - r.independent.crps),
      crps_difference_ci: clusterInterval(rows, (s) => mean(s, (r) => r.crps - r.independent.crps)),
      within_difference_ci: clusterInterval(rows, (s) => mean(s, (r) =>
        (r.p25 <= r.actual && r.actual <= r.p90) - (r.independent.p25 <= r.actual && r.actual <= r.independent.p90))),
    };
  };
  const paired = (field) => ({
    solver: mean(baseline, (r) => r["solver_" + field]), naive: mean(baseline, (r) => r["naive_" + field]),
    difference: mean(baseline, (r) => r["solver_" + field] - r["naive_" + field]),
    ci: clusterInterval(baseline, (s) => mean(s, (r) => r["solver_" + field] - r["naive_" + field])),
    solver_ahead_games: baseline.filter((r) => r["solver_" + field] > r["naive_" + field]).length,
    naive_ahead_games: baseline.filter((r) => r["solver_" + field] < r["naive_" + field]).length,
  });

  return {
    snapshots: files.length, outcome_games: games.size, replay_games: latest.size,
    portfolio_games: published.size, participation_rows: participation.size, omissions, player_outcome_kinds: kinds,
    players: {stat_rows: summary(statRows), recovered_stat_rows: summary(recovered),
      as_entered: summary(asEntered), played: summary(played)},
    players_by_cohort: groupBy(asEntered, (r) => r.cohort),
    by_position: groupBy(asEntered, (r) => r.position),
    by_position_depth: groupBy(asEntered, (r) => r.position + " " + r.depth),
    by_cohort_position_depth: groupBy(asEntered.filter((r) => r.cohort === "three_source"),
      (r) => r.position + " " + r.depth),
    lineups: {as_entered: summary(lineups), stat_rows_only: summary(lineups.filter((r) => r.stat_rows_only)),
      by_cohort: Object.fromEntries(["three_source", "earlier"].map((c) => [c, summary(lineups.filter((r) => r.cohort === c))]))},
    correlation_ab: {all: ab(lineups), three_source: ab(lineups.filter((r) => r.cohort === "three_source"))},
    baseline: baseline.length ? {games: baseline.length, best: paired("best"), top3: paired("top3"), mean: paired("mean"),
      sim_best: paired("sim_best"), mean_shared_entries: mean(baseline, (r) => r.shared_entries / r.entries)} : {games: 0},
    player_rows: players, lineup_rows: lineups, baseline_rows: baseline,
  };
}

module.exports = {rng, pit, crps, shuffled, clusterInterval, summary, outcomeFor, naivePortfolio,
  frozenRecords, modelOutcomes, THREE_SOURCE};

if (require.main === module) console.log(JSON.stringify(run(), null, 2));
