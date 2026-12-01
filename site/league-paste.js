/* The league page without Yahoo's API: rosters pasted from Yahoo's own pages.
 *
 * Yahoo now approves each app before its Fantasy API answers, so until that
 * happens the page reads rosters the way a person does: you copy a team page
 * (Ctrl+A, Ctrl+C) and paste it. This file finds the players in that text,
 * prices them with the run's published projections (`data/lineup/pool.json`
 * plus the lineup roster), and answers the same questions the API version
 * does: best lineups, matchup odds, and which available players would help.
 *
 * Nothing here is a second projection. Every number comes from the Python run;
 * the slot rules are `LineupPicker.pick`, the lineup page's own optimizer.
 */

"use strict";

var LeaguePaste = (function () {
  var Picker = (typeof LineupPicker !== "undefined") ? LineupPicker
    : (typeof require === "function" ? require("./lineup-picker.js") : null);

  // Yahoo team codes that differ from the pipeline's (lineup_optimizer.TEAM_MAP).
  var TEAM_MAP = { JAX: "JAC", LAR: "LA", STL: "LA", WSH: "WAS", OAK: "LV", SD: "LAC" };
  var SUFFIX = /\s*\b(Jr\.?|Sr\.?|II|III|IV|V|VI|VII|VIII|IX|X)(?=\s|$|[^A-Za-z])/gi;
  // P25 -> P90 of a normal spans 0.6745 + 1.2816 standard deviations.
  var BAND_SDS = 1.9561;

  /* `lineup_optimizer.normalize_name`, so a pasted name meets the same key. */
  function normalize(value) {
    if (typeof value !== "string") return "";
    var v = value.normalize("NFKD").replace(/[̀-ͯ]/g, "");
    v = v.replace(SUFFIX, "");
    v = v.replace(/[*+.'’-]/g, "");
    return v.replace(/\s+/g, " ").trim().toLowerCase();
  }

  function team(code) {
    var c = String(code || "").trim().toUpperCase();
    return TEAM_MAP[c] || c;
  }

  /* Pasted text as one lowercase, punctuation-free line of words. */
  function flatten(text) {
    var v = String(text || "").normalize("NFKD").replace(/[̀-ͯ]/g, "");
    v = v.replace(/[*+.'’]/g, "").replace(/[^A-Za-z0-9]+/g, " ");
    return " " + v.trim().toLowerCase() + " ";
  }

  /* Every projected player, keyed for the three ways Yahoo writes a name. */
  function buildIndex(rows) {
    var byKey = {}, byInitial = {}, defByTeam = {}, list = [];
    rows.forEach(function (row) {
      if (!row || !row.key || byKey[row.key]) return;
      byKey[row.key] = row;
      list.push(row);
      if (row.pos === "DEF") {
        defByTeam[team(row.team)] = row;
        return;
      }
      var parts = row.key.split(" ");
      if (parts.length >= 2) {
        var initial = parts[0].charAt(0) + " " + parts.slice(1).join(" ");
        (byInitial[initial] = byInitial[initial] || []).push(row);
      }
    });
    return { byKey: byKey, byInitial: byInitial, defByTeam: defByTeam, rows: list };
  }

  /* The players named in a pasted Yahoo page, in the order the page lists them.
   *
   * Full names are found anywhere in the text. "J. Smith" style names count
   * only when exactly one projected player fits. Defenses are found by full
   * name ("Denver Broncos") or Yahoo's "Den - DEF" tag; a bare nickname is
   * too likely to be an opponent label.
   */
  function parse(text, index) {
    var flat = flatten(text), found = {}, hits = [];
    function add(row, at) {
      if (row && !found[row.key]) { found[row.key] = true; hits.push({ row: row, at: at }); }
    }
    index.rows.forEach(function (row) {
      var at = flat.indexOf(" " + row.key + " ");
      if (at >= 0) add(row, at);
    });
    var raw = String(text || "");
    // A match in the raw text, placed in the flattened text's coordinates so
    // every hit sorts into page order together.
    function at(rawIndex) { return flatten(raw.slice(0, rawIndex)).length - 1; }
    var initials = /\b([A-Z])\.\s*([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+)?)/g, m;
    while ((m = initials.exec(raw))) {
      var last = normalize(m[2]);
      var options = index.byInitial[m[1].toLowerCase() + " " + last]
        || index.byInitial[m[1].toLowerCase() + " " + last.split(" ")[0]];
      if (options && options.length === 1) add(options[0], at(m.index));
    }
    var tags = /\b([A-Za-z]{2,3})\s*-\s*DEF\b/g;
    while ((m = tags.exec(raw))) add(index.defByTeam[team(m[1])], at(m.index));
    hits.sort(function (a, b) { return a.at - b.at; });
    return hits.map(function (h) { return h.row; });
  }

  function sd(row) {
    if (typeof row.floor === "number" && typeof row.ceiling === "number" && row.ceiling > row.floor) {
      return (row.ceiling - row.floor) / BAND_SDS;
    }
    return 0.4 * (row.mean || 0);
  }

  function erf(x) {  // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
    var s = x < 0 ? -1 : 1; x = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * x);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }

  function winProbability(a, b) {
    var spread = Math.sqrt(a.sd * a.sd + b.sd * b.sd), diff = a.mean - b.mean;
    if (!(spread > 0)) return diff > 0 ? 1 : diff < 0 ? 0 : 0.5;
    return Math.round(5000 * (1 + erf(diff / (spread * Math.SQRT2)))) / 10000;
  }

  /* Best lineup of `rows` under the run's slot rules, with its mean and spread.
   * A player Sleeper does not project this week is never started. */
  function lineup(rows, rules) {
    var playable = rows.filter(function (r) { return !r.unavailable; });
    var picked = Picker.pick(playable, { slots: rules.slots, flexEligible: rules.flexEligible });
    var mean = 0, variance = 0;
    picked.starters.forEach(function (r) { mean += r.mean || 0; variance += Math.pow(sd(r), 2); });
    var starters = {};
    picked.starters.forEach(function (r) { starters[r.key] = true; });
    return {
      starters: picked.starters,
      bench: rows.filter(function (r) { return !starters[r.key]; }),
      mean: Math.round(mean * 100) / 100,
      sd: Math.round(Math.sqrt(variance) * 100) / 100,
      empty: Object.keys(rules.slots).reduce(function (n, k) { return n + rules.slots[k]; }, 0)
        - picked.starters.length
    };
  }

  /* Available players who raise my best lineup, each with the cheapest drop.
   * Equal gains drop the lower projection, so a bye-week star is kept over a
   * healthy backup only when the numbers say so; the page warns either way. */
  function adds(mine, available, rules, limit) {
    var base = lineup(mine, rules).mean, out = [];
    available.forEach(function (candidate) {
      if (candidate.unavailable || !(candidate.mean > 0)) return;
      var best = null;
      mine.forEach(function (drop) {
        var trial = mine.filter(function (r) { return r !== drop; }).concat([candidate]);
        var gain = Math.round((lineup(trial, rules).mean - base) * 100) / 100;
        if (!best || gain > best.gain || (gain === best.gain && (drop.mean || 0) < (best.drop.mean || 0))) {
          best = { add: candidate, drop: drop, gain: gain };
        }
      });
      if (best && best.gain >= 0.25) out.push(best);
    });
    out.sort(function (a, b) { return b.gain - a.gain || (a.add.player < b.add.player ? -1 : 1); });
    return out.slice(0, limit || 15);
  }

  return {
    normalize: normalize, buildIndex: buildIndex, parse: parse, lineup: lineup,
    winProbability: winProbability, adds: adds, sd: sd
  };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = LeaguePaste;
}
