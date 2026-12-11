// Run from the repository root:
//   node tools/replay_zero_rates.js > zero_rate_replay.json
//
// Would depth-specific zero rates make the tournament optimizer better?
//
// Time split, so the test games never inform the fit:
//   Fit   Each (position, depth) group's actual zero rate, from frozen player
//         pools in games that kicked off before the cutoff, graded as entered
//         (see tools/grade_showdown_ranges.js). Each player's new zero rate
//         is that group rate, shrunk toward his own archived rate by
//         n / (n + SHRINK). Team defenses are left alone.
//   Test  Every later game with a published portfolio is solved twice by the
//         page's tournament solver, with the archived zero rates and with the
//         fitted ones, for the same number of entries. Both, the naive top-N
//         by projection and the published portfolio are scored on actual
//         points.
//
// A projection is a mean, so a higher zero rate leaves it unchanged and moves
// weight to bigger non-zero scores. The spread of the non-zero part is held
// fixed and the total CV recomputed: the worker holds the total CV fixed, and
// at a deep reserve's real zero rate that would leave no non-zero spread.
//
// Default cutoff: the median kickoff among games with a published portfolio.
//
// Artifact mode compares two production calibration files by position and
// depth bucket instead (the fitted one must be trained before the cutoff):
//   node tools/replay_zero_rates.js --fitted new.json --baseline model/zero_score_calibration.json
"use strict";
const path = require("node:path");
const worker = require("../site/showdown-worker.js");
const grader = require("./grade_showdown_ranges.js");

const SHRINK = 40;
const MAX_DEPTH = 5;                 // depth 5 and beyond share one group
const MAX_ZERO = 0.95;

const groupOf = (p) => p.pos === "DEF" ? null : p.pos + " " + Math.min(Number(p.depth) || 1, MAX_DEPTH);

// Positive-part CV implied by a total CV and zero rate (the worker's conditionalCv, squared).
const positiveCv2 = (cv, zero) => Math.max(cv * cv * (1 - zero) - zero, 1e-12);

// The player's total CV with a new zero rate and the same positive-part spread.
function rezero(player, zero) {
  const z0 = Number(player.zero) || 0;
  const c2 = positiveCv2(player.cv, z0);
  return {...player, zero, cv: Math.sqrt((c2 + zero) / (1 - zero))};
}

/* rows: [{group, zero_model, actual}] -> {group: {n, actual_zero, model_zero, weight}} */
function fitRates(rows, shrink = SHRINK) {
  const groups = {};
  for (const r of rows) {
    if (!r.group) continue;
    const g = (groups[r.group] ||= {n: 0, zeros: 0, model: 0});
    g.n++; g.zeros += r.actual === 0; g.model += r.zero_model;
  }
  return Object.fromEntries(Object.entries(groups).sort(([a], [b]) => a.localeCompare(b, "en", {numeric: true}))
    .map(([k, g]) => [k, {n: g.n, actual_zero: g.zeros / g.n, model_zero: g.model / g.n, weight: g.n / (g.n + shrink)}]));
}

function applyRates(model, rates) {
  return {...model, players: model.players.map((p) => {
    const fit = rates[groupOf(p)];
    if (!fit || p.marginal) return p;
    const z0 = Number(p.zero) || 0;
    return rezero(p, Math.min(MAX_ZERO, fit.weight * fit.actual_zero + (1 - fit.weight) * z0));
  })};
}

// A production zero-calibration artifact (model/zero_score_calibration.json):
// zero rate by position and depth bucket (4 = 4 and deeper), each player's
// positive shape kept.
function applyArtifact(model, artifact) {
  return {...model, players: model.players.map((p) => {
    const table = artifact.zero[p.pos];
    if (!table || p.marginal) return p;
    return rezero(p, Number(table[String(Math.min(Math.max(Number(p.depth) || 1, 1), 4))]));
  })};
}

function scoreEntries(entries, outcomes) {
  const values = entries.map(({ids, superstar}) => ids.some((i) => outcomes[i] == null) ? null
    : ids.reduce((s, i) => s + outcomes[i].points, 0) + 0.5 * outcomes[superstar].points);
  if (values.some((v) => v === null)) return null;
  const sorted = [...values].sort((a, b) => b - a);
  return {best: sorted[0], top3: sorted.slice(0, 3).reduce((a, b) => a + b, 0) / Math.min(3, sorted.length),
    mean: values.reduce((a, b) => a + b, 0) / values.length};
}

// Share of entries holding a non-QB player at depth 3 or deeper.
function deepShare(entries, players) {
  return entries.filter((e) => e.ids.some((i) => players[i].pos !== "QB" && players[i].pos !== "DEF" &&
    Number(players[i].depth) >= 3)).length / entries.length;
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) args[argv[i].replace(/^--/, "")] = argv[i + 1];
  return args;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  worker.setSolver(await require(path.join(__dirname, "../site/vendor/highs/highs.js"))());
  const frozen = grader.frozenRecords();
  const kickoff = (record) => Date.parse(record.model.kickoff_utc);
  const portfolioGames = [...frozen.published].sort(([, a], [, b]) => kickoff(a) - kickoff(b));
  const cutoff = args.cutoff ? Date.parse(args.cutoff)
    : kickoff(portfolioGames[Math.floor(portfolioGames.length / 2)][1]);

  // Fit on the earlier games' frozen player pools.
  const training = [], testPlayers = [];
  for (const [game, record] of frozen.latest) {
    const outcomes = grader.modelOutcomes(record, game, frozen);
    const target = kickoff(record) < cutoff ? training : testPlayers;
    record.model.players.forEach((p, i) => {
      if (outcomes[i]) target.push({game, group: groupOf(p), zero_model: Number(p.zero) || 0, actual: outcomes[i].points, player: p});
    });
  }
  const rates = fitRates(training);
  // Artifact mode: compare two production calibration files instead.
  const load = (file) => file && JSON.parse(require("node:fs").readFileSync(file, "utf8"));
  const fittedArtifact = load(args.fitted), baselineArtifact = load(args.baseline);
  if (fittedArtifact && Date.parse(fittedArtifact.last_training_kickoff) >= cutoff) {
    throw Error("The fitted artifact was trained on games at or after the cutoff");
  }
  const fittedModel = (m) => fittedArtifact ? applyArtifact(m, fittedArtifact) : applyRates(m, rates);
  const baselineModel = (m) => baselineArtifact ? applyArtifact(m, baselineArtifact) : m;
  const zeroOf = (artifact, p) => Number(artifact.zero[p.pos][String(Math.min(Math.max(Number(p.depth) || 1, 1), 4))]);

  // Calibration on the later games, before and after.
  const testRows = testPlayers.filter((r) => r.group).map((r) => {
    const fit = rates[r.group];
    const z1 = fittedArtifact ? zeroOf(fittedArtifact, r.player)
      : fit ? Math.min(MAX_ZERO, fit.weight * fit.actual_zero + (1 - fit.weight) * r.zero_model) : r.zero_model;
    const z0 = baselineArtifact ? zeroOf(baselineArtifact, r.player) : r.zero_model;
    return {game: r.game, group: r.group, actual: r.actual, z0, z1};
  });
  const gap = (rows, key) => ({gap: rows.reduce((s, r) => s + (r.actual === 0) - r[key], 0) / rows.length,
    ci: grader.clusterInterval(rows, (s) => s.reduce((t, r) => t + (r.actual === 0) - r[key], 0) / s.length)});
  const brier = (rows, key) => rows.reduce((s, r) => s + ((r.actual === 0) - r[key]) ** 2, 0) / rows.length;
  const calibration = {
    players: testRows.length, games: new Set(testRows.map((r) => r.game)).size,
    actual_zero: testRows.filter((r) => r.actual === 0).length / testRows.length,
    current: {...gap(testRows, "z0"), brier: brier(testRows, "z0")},
    fitted: {...gap(testRows, "z1"), brier: brier(testRows, "z1")},
    brier_change_ci: grader.clusterInterval(testRows, (s) => brier(s, "z1") - brier(s, "z0")),
    by_group: Object.fromEntries([...new Set(testRows.map((r) => r.group))].sort((a, b) => a.localeCompare(b, "en", {numeric: true}))
      .map((g) => { const rows = testRows.filter((r) => r.group === g);
        return [g, {n: rows.length, actual_zero: rows.filter((r) => r.actual === 0).length / rows.length,
          current_zero: rows.reduce((s, r) => s + r.z0, 0) / rows.length,
          fitted_zero: rows.reduce((s, r) => s + r.z1, 0) / rows.length}]; })),
  };

  // Re-solve each later portfolio game both ways.
  const games = [], skipped = [];
  const tests = portfolioGames.filter(([, r]) => kickoff(r) >= cutoff).slice(0, Number(args.limit) || Infinity);
  for (const [game, record] of tests) {
    const {model} = record;
    const outcomes = grader.modelOutcomes(record, game, frozen);
    const count = model.reference.portfolio.length;
    if (!(model.salary_cap > 0)) { skipped.push({game, reason: "no salary cap"}); continue; }
    const solveWith = (m) => {
      worker.setModel(m);
      return worker.solve({contest: "tournament", entries: count, salaryCap: m.salary_cap, detail: "full"}).entries;
    };
    const started = Date.now();
    const current = solveWith(baselineModel(model));
    const fitted = solveWith(fittedModel(model));
    worker.setModel(model);
    const naive = grader.naivePortfolio(model, count);
    const portfolios = {current, fitted, naive, published: model.reference.portfolio};
    const scores = Object.fromEntries(Object.entries(portfolios).map(([k, v]) => [k, scoreEntries(v, outcomes)]));
    if (Object.values(scores).some((v) => v === null)) { skipped.push({game, reason: "unknown outcome in an entry"}); continue; }
    const key = (e) => [...e.ids].sort((a, b) => a - b).join(",") + "*" + e.superstar;
    const currentKeys = new Set(current.map(key));
    games.push({game, kickoff_utc: model.kickoff_utc, matchup: model.matchup, entries: count, scores,
      shared_entries: fitted.filter((e) => currentKeys.has(key(e))).length,
      deep_share: {current: deepShare(current, model.players), fitted: deepShare(fitted, model.players)}});
    process.stderr.write(`${games.length}/${tests.length} ${model.matchup} ${((Date.now() - started) / 1000).toFixed(0)}s\n`);
  }

  const paired = (a, b, field) => {
    const d = (r) => r.scores[a][field] - r.scores[b][field];
    return {[a]: games.reduce((s, r) => s + r.scores[a][field], 0) / games.length,
      [b]: games.reduce((s, r) => s + r.scores[b][field], 0) / games.length,
      difference: games.reduce((s, r) => s + d(r), 0) / games.length,
      ci: grader.clusterInterval(games, (s) => s.reduce((t, r) => t + d(r), 0) / s.length),
      ahead: games.filter((r) => d(r) > 0).length, behind: games.filter((r) => d(r) < 0).length};
  };
  const comparisons = {};
  for (const [a, b] of [["fitted", "current"], ["current", "naive"], ["fitted", "naive"]]) {
    comparisons[a + "_vs_" + b] = Object.fromEntries(["best", "top3", "mean"].map((f) => [f, paired(a, b, f)]));
  }
  const best = comparisons.fitted_vs_current.best;
  console.log(JSON.stringify({
    cutoff_utc: new Date(cutoff).toISOString(), shrink: fittedArtifact ? null : SHRINK,
    fitted_artifact: args.fitted || null, baseline_artifact: args.baseline || null,
    ship_rule: "fitted best actual entry not worse than current (95% CI lower bound above -1 FP) and the test-game zero gap closes",
    ship: games.length >= 2 && best.ci[0] > -1 && Math.abs(calibration.fitted.gap) < Math.abs(calibration.current.gap),
    training: {players: training.length, games: new Set(training.map((r) => r.game)).size},
    rates, calibration, test_games: games.length, skipped, comparisons,
    deep_share: {current: games.reduce((s, r) => s + r.deep_share.current, 0) / games.length,
      fitted: games.reduce((s, r) => s + r.deep_share.fitted, 0) / games.length},
    mean_shared_entries: games.reduce((s, r) => s + r.shared_entries / r.entries, 0) / games.length,
    games,
  }, null, 2));
}

module.exports = {groupOf, positiveCv2, rezero, fitRates, applyRates, applyArtifact, scoreEntries, deepShare};

if (require.main === module) main().catch((error) => { console.error(error); process.exit(1); });
