// Run from the repository root:
//   node tools/export_as_entered_outcomes.js > model/as_entered_outcomes_2026.csv
//
// One row per player in each game's latest frozen pre-kickoff Showdown pool,
// scored as entered (tools/grade_showdown_ranges.js): a stat row, a stat row
// recovered by name, a played zero, or a zero for a player who did not play.
// Players with unknown outcomes are left out. Depth is the frozen model's.
//
// The columns are the ones tools/build_zero_score_calibration.py reads:
//   python tools/build_zero_score_calibration.py \
//     --source model/as_entered_outcomes_2026.csv --population as_entered
"use strict";
const grader = require("./grade_showdown_ranges.js");

const COLUMNS = ["game_id", "kickoff_utc", "player", "position", "depth", "projected_fp",
  "actual_yahoo_fp", "outcome_kind", "cohort"];

function rows(frozen = grader.frozenRecords()) {
  const out = [];
  for (const [game, record] of frozen.latest) {
    const outcomes = grader.modelOutcomes(record, game, frozen);
    const kickoff = new Date(record.model.kickoff_utc).toISOString();
    record.model.players.forEach((p, i) => {
      const o = outcomes[i];
      if (!o) return;
      out.push({game_id: game, kickoff_utc: kickoff, player: p.name, position: p.pos,
        depth: Number(p.depth) || 1, projected_fp: p.fp, actual_yahoo_fp: o.points, outcome_kind: o.kind,
        // build_zero_score_calibration fits only zero rates; positive-shape
        // residuals are read from the "sleeper" cohort and are not used.
        cohort: grader.THREE_SOURCE.test(p.source || "") ? "three_source" : "earlier"});
    });
  }
  return out.sort((a, b) => a.kickoff_utc.localeCompare(b.kickoff_utc) || a.game_id.localeCompare(b.game_id) ||
    a.player.localeCompare(b.player));
}

function csv(records) {
  const cell = (v) => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
  return [COLUMNS.join(","), ...records.map((r) => COLUMNS.map((c) => cell(r[c])).join(","))].join("\n") + "\n";
}

module.exports = {rows, csv, COLUMNS};

if (require.main === module) process.stdout.write(csv(rows()));
