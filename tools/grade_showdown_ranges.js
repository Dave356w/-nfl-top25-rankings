// Run from the repository root: node tools/grade_showdown_ranges.js > ranges.json
"use strict";
const fs = require("node:fs");
const zlib = require("node:zlib");
const worker = require("../site/showdown-worker.js");
const archive = "site/data/projection_archive";
const excluded = JSON.parse(fs.readFileSync(archive + "/excluded_snapshots.json")).excluded;
const actuals = new Map();
const games = new Set();
const rows = fs.readFileSync("model/actual_results_2026.csv", "utf8").trim().split(/\r?\n/);
if (rows.shift() !== "game_id,player_key,actual_fp,realized_at_utc") throw Error("Unexpected outcome columns");
for (const line of rows) {
  const [game, player, points, time] = line.split(",");
  const key = game + "/" + player;
  if (actuals.has(key) || !points || !Number.isFinite(Number(points))) throw Error("Invalid outcome " + key);
  actuals.set(key, {points: Number(points), time: Date.parse(time)});
  games.add(game);
}

const latest = new Map(), published = new Map();
const files = fs.readdirSync(archive + "/snapshots").filter(f => f.endsWith(".json.gz")).sort();
for (const file of files) {
  const snapshot = JSON.parse(zlib.gunzipSync(fs.readFileSync(archive + "/snapshots/" + file)));
  if (Object.hasOwn(excluded, snapshot.snapshot_id)) continue;
  for (const model of snapshot.showdown_models || []) {
    const game = model.game_id;
    if (!games.has(game)) continue;
    const time = Math.max(...[snapshot.snapshot_id, snapshot.captured_utc, model.generated_utc].map(Date.parse));
    if (!(time < Date.parse(model.kickoff_utc))) continue;
    const predictions = snapshot.predictions.filter(row => row.game_id === game);
    const record = {file, model, time, predictions};
    if (time > (latest.get(game)?.time ?? -Infinity)) latest.set(game, record);
    if (model.reference?.portfolio?.length && time > (published.get(game)?.time ?? -Infinity)) published.set(game, record);
  }
}

function grade(draws, actual, projection) {
  let zeros = 0;
  for (const value of draws) if (value === 0) zeros++;
  draws.sort();
  return {actual, projection, p25: draws[worker.quantileIndex(.25)], p90: draws[worker.quantileIndex(.90)],
    zero_probability: zeros / draws.length};
}

const players = [], lineups = [], omissions = {players: 0, lineups: 0};
for (const [game, playerRecord] of latest) {
  const lineupRecord = published.get(game);
  for (const record of new Set([playerRecord, lineupRecord].filter(Boolean))) {
    const {model, predictions, file} = record;
    const count = model.settings.simulations;
    worker.setModel(model);
    worker.simulate(count, model.settings.random_seed);
    const outcomes = model.players.map((p, index) => {
      const matches = predictions.filter(r => r.player === p.name && r.team === p.team &&
        r.position === p.pos && r.salary === p.salary);
      if (matches.length > 1) throw Error("Ambiguous archived identity: " + p.name);
      const row = matches[0];
      const outcome = row && row.source !== "manual override" && actuals.get(game + "/" + row.player_key);
      if (!outcome) {
        if (record === playerRecord) omissions.players++;
        return null;
      }
      if (!(outcome.time > Date.parse(model.kickoff_utc))) throw Error("Invalid settlement: " + game);
      if (record === playerRecord) players.push({game, file, name:p.name, position:p.pos, depth:p.depth,
        ...grade(worker.playerDraws(index), outcome.points, p.fp)});
      return outcome.points;
    });
    if (record !== lineupRecord) continue;
    const seen = new Set();
    for (const {ids, superstar} of model.reference.portfolio) {
      if (ids.length !== 5 || new Set(ids).size !== 5 || !ids.includes(superstar) ||
          ids.some(i => !Number.isInteger(i) || i < 0 || i >= outcomes.length)) throw Error("Invalid archived roster");
      const key = [...ids].sort((a,b)=>a-b).join(",") + "*" + superstar;
      if (seen.has(key)) continue;
      seen.add(key);
      if (ids.some(i => outcomes[i] == null)) { omissions.lineups++; continue; }
      const draws = new Float64Array(count);
      worker.scoreInto(draws, ids, 0, superstar);
      const weighted = values => ids.reduce((s,i)=>s+values[i], 0) + .5 * values[superstar];
      lineups.push({game, file, members:ids.map(i=>model.players[i].name), superstar:model.players[superstar].name,
        ...grade(draws, weighted(outcomes), weighted(model.players.map(p=>p.fp)))});
    }
  }
}

function summary(records) {
  if (!records.length) return {n:0};
  const avg = f => records.reduce((sum, r)=>sum+f(r),0) / records.length;
  return {n:records.length, games:new Set(records.map(r=>r.game)).size,
    mae:avg(r=>Math.abs(r.projection-r.actual)), bias:avg(r=>r.projection-r.actual),
    zero:avg(r=>r.actual===0), simulated_zero:avg(r=>r.zero_probability),
    below_p25:avg(r=>r.actual<r.p25), equal_p25:avg(r=>r.actual===r.p25),
    below_p90:avg(r=>r.actual<r.p90), equal_p90:avg(r=>r.actual===r.p90),
    within:avg(r=>r.p25<=r.actual && r.actual<=r.p90)};
}
function groups(key) {
  const grouped = new Map();
  for (const row of players) {
    const group = key(row);
    if (!grouped.has(group)) grouped.set(group, []);
    grouped.get(group).push(row);
  }
  return Object.fromEntries([...grouped].sort(([a],[b])=>a.localeCompare(b)).map(([k,v])=>[k,summary(v)]));
}
console.log(JSON.stringify({snapshots:files.length, outcome_games:games.size, replay_games:latest.size,
  portfolio_games:published.size, omissions, players:summary(players), lineups:summary(lineups),
  by_position:groups(r=>r.position), by_position_depth:groups(r=>r.position+" "+r.depth),
  player_rows:players, lineup_rows:lineups},null,2));
