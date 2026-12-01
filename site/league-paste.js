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
    // Same characters `normalize` deletes, so "Smith-Njigba" stays one word;
    // a spaced dash ("Det - RB") is still a separator.
    v = v.replace(/(\w)-(?=\w)/g, "$1").replace(/[*+.'’]/g, "").replace(/[^A-Za-z0-9]+/g, " ");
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

  // ---------------------------------------------------- Yahoo player list
  /* A page saved from Chrome: plain HTML, or MHTML (Ctrl+S), possibly of the
   * view-source tab. Returns the page's own HTML source. */
  function pageSource(text) {
    var t = String(text || "");
    if (/^\s*From:|MIME-Version:/i.test(t.slice(0, 2000)) && /multipart\/related/i.test(t.slice(0, 4000))) {
      t = mhtmlHtml(t);
    }
    if (t.indexOf('class="line-content"') >= 0) t = viewSource(t);
    return t;
  }

  function mhtmlHtml(t) {
    var b = /boundary="([^"]+)"/i.exec(t);
    var parts = b ? t.split("--" + b[1]) : [t];
    for (var i = 0; i < parts.length; i++) {
      var part = parts[i], split = part.search(/\r?\n\r?\n/);
      if (split < 0) continue;
      var head = part.slice(0, split), body = part.slice(split).replace(/^\s+/, "");
      if (!/Content-Type:\s*text\/html/i.test(head)) continue;
      return /quoted-printable/i.test(head) ? quotedPrintable(body) : body;
    }
    return t;
  }

  function quotedPrintable(body) {
    var soft = body.replace(/=\r?\n/g, ""), bytes = [];
    for (var i = 0; i < soft.length; i++) {
      var c = soft.charAt(i);
      if (c === "=" && /^[0-9A-F]{2}$/i.test(soft.substr(i + 1, 2))) {
        bytes.push(parseInt(soft.substr(i + 1, 2), 16)); i += 2;
      } else {
        bytes.push(soft.charCodeAt(i) & 0xff);
      }
    }
    return new TextDecoder("utf-8").decode(new Uint8Array(bytes));
  }

  function entities(s) {
    return String(s).replace(/&#x([0-9a-f]+);/gi, function (_m, h) { return String.fromCodePoint(parseInt(h, 16)); })
      .replace(/&#(\d+);/g, function (_m, d) { return String.fromCodePoint(+d); })
      .replace(/&nbsp;/g, " ").replace(/&quot;/g, '"').replace(/&#39;|&apos;/g, "'")
      .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
  }

  function text(html) {
    return entities(String(html).replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
  }

  /* Chrome's view-source page wraps each source line in a table cell. */
  function viewSource(t) {
    var out = [], re = /<td class="line-content">([\s\S]*?)<\/td><\/tr>/g, m;
    while ((m = re.exec(t))) out.push(entities(m[1].replace(/<[^>]+>/g, "")));
    return out.join("\n");
  }

  /* Rows of Yahoo's league Players page: who each player is, who owns him
   * (a team number and name, or waivers/free agent), and % rostered.
   * Each row is sliced from one player name to the next, because weather
   * tooltips carry table markup of their own. */
  function yahooPlayers(source, index) {
    var src = pageSource(source);
    var starts = [], re = /ysf-player-name/g, m;
    while ((m = re.exec(src))) starts.push(m.index);
    var mine = /[?&](?:amp;)?mid=(\d+)/.exec(src);
    var result = { myTeamId: mine ? mine[1] : null, teams: {}, players: [], unmatched: [], teamPage: null,
                   leagueTeams: {} };
    // Yahoo's league navigation names every team: /f1/<league>/<team>/team?...
    var nav = /<a[^>]+href="[^"]*\/f1\/\d+\/(\d+)\/team\?[^"]*"[^>]*>([^<]+)<\/a>/g, n;
    while ((n = nav.exec(src))) {
      var navName = entities(n[2]).trim();
      if (navName && !result.leagueTeams[n[1]]) result.leagueTeams[n[1]] = navName;
    }
    // A team's own page (/f1/<league>/<team>) has no owner column: every row
    // belongs to that team, and each row's <tr data-pos> is the slot it is set in.
    var canon = /<link[^>]+rel="canonical"[^>]+href="[^"]*\/f1\/\d+\/(\d+)"/.exec(src);
    var isTeamPage = canon && src.indexOf("Roster Status") < 0;
    if (isTeamPage) {
      var title = /<title>([^<]*)<\/title>/.exec(src);
      var teamName = title ? entities(title[1]).split(" | ")[0].replace(/^.* - /, "").trim() : "Team " + canon[1];
      result.teamPage = canon[1];
      result.teams[canon[1]] = teamName;
      if (/<tr[^>]*class="[^"]*\beditable\b/.test(src)) result.myTeamId = canon[1];
      // The navigation lists the other teams; this page's own team is one too.
      if (Object.keys(result.leagueTeams).length) result.leagueTeams[canon[1]] = teamName;
    }
    starts.forEach(function (start, k) {
      var row = src.slice(start, k + 1 < starts.length ? starts[k + 1] : start + 20000)
        .replace(/data-tooltip="[^"]*"/g, "");
      var name = /<a [^>]*class="[^"]*\bname\b[^"]*"[^>]*>([^<]+)<\/a>/.exec(row);
      var tag = /<span class="Fz-xxs">([^<]+)<\/span>/.exec(row);
      if (!name) return;
      var owner = isTeamPage ? null : /class="Ta-start Nowrap Bdrend[^"]*"><div[^>]*>([\s\S]*?)<\/div><\/td>/.exec(row);
      var ownerHtml = owner ? owner[1] : "";
      var link = isTeamPage ? [null, canon[1]] : /href="\/f1\/\d+\/(\d+)"/.exec(ownerHtml);
      var status = isTeamPage ? "" : text(ownerHtml);
      // A team page shows % started before % rostered; the Players page only % rostered.
      var pcts = row.match(/<div\s*>(\d+)%<\/div>/g) || [];
      var pct = pcts.length ? /(\d+)%/.exec(pcts[isTeamPage && pcts.length > 1 ? 1 : 0]) : null;
      var tr = src.lastIndexOf("<tr", start);
      var slot = isTeamPage && tr >= 0 ? /data-pos="([^"]+)"/.exec(src.slice(tr, start)) : null;
      var label = entities(name[1]).trim() + "\n" + (tag ? entities(tag[1]) : "");
      var hit = parse(label, index)[0];
      var yid = /data-ys-playerid="(\d+)"/.exec(row);
      var entry = {
        key: hit ? hit.key : null, name: entities(name[1]).trim(), yahooId: yid ? yid[1] : null,
        team: link ? link[1] : null, status: link ? null : (status || "FA"),
        percentOwned: pct ? +pct[1] : null, slot: slot ? slot[1] : null
      };
      if (link && !isTeamPage) result.teams[link[1]] = status;
      if (hit) result.players.push(entry); else result.unmatched.push(entry.name);
    });
    return result;
  }

  /* Several loaded pages as one view; a later page wins for the same player,
   * and a team's own page replaces everything earlier pages said it owns. */
  function mergeLists(lists) {
    var merged = { myTeamId: null, teams: {}, players: {}, unmatched: [], teamPages: [], leagueTeams: {} };
    lists.forEach(function (list) {
      if (!list) return;
      Object.keys(list.leagueTeams || {}).forEach(function (id) {
        merged.leagueTeams[id] = list.leagueTeams[id];
        if (!merged.teams[id]) merged.teams[id] = list.leagueTeams[id];
      });
      merged.myTeamId = list.myTeamId || merged.myTeamId;
      (list.teamPages || []).forEach(function (id) {
        if (merged.teamPages.indexOf(id) < 0) merged.teamPages.push(id);
      });
      if (list.teamPage) {
        Object.keys(merged.players).forEach(function (key) {
          if (merged.players[key].team === list.teamPage) delete merged.players[key];
        });
        if (merged.teamPages.indexOf(list.teamPage) < 0) merged.teamPages.push(list.teamPage);
      }
      Object.keys(list.teams || {}).forEach(function (id) { merged.teams[id] = list.teams[id]; });
      (list.players || []).forEach(function (p) { merged.players[p.key] = p; });
      merged.unmatched = merged.unmatched.concat(list.unmatched || []);
    });
    return merged;
  }

  /* Start/sit moves from the lineup as set in Yahoo to the best one. `rows`
   * carry `slot` from a team page; BN and IR are the bench. */
  function lineupChanges(rows, rules) {
    var bench = { BN: 1, IR: 1, "IR+": 1, NA: 1 };
    var set = rows.filter(function (r) { return r.slot && !bench[r.slot]; });
    var best = lineup(rows, rules).starters;
    var inSet = {}, inBest = {};
    set.forEach(function (r) { inSet[r.key] = true; });
    best.forEach(function (r) { inBest[r.key] = true; });
    var start = best.filter(function (r) { return !inSet[r.key]; })
      .sort(function (a, b) { return (b.mean || 0) - (a.mean || 0); });
    var sit = set.filter(function (r) { return !inBest[r.key]; })
      .sort(function (a, b) { return (a.mean || 0) - (b.mean || 0); });
    return start.map(function (r, i) {
      var out = sit[i] || null;
      return { start: r, bench: out, gain: Math.round(((r.mean || 0) - (out ? out.mean || 0 : 0)) * 100) / 100 };
    }).filter(function (m) { return m.gain >= 0.25 || !m.bench; });
  }

  /* True once a team page has been loaded for every team in the league, so
   * anyone on none of them is available. */
  function allRostersLoaded(list) {
    var ids = Object.keys((list && list.leagueTeams) || {});
    return ids.length > 0 && ids.every(function (id) { return (list.teamPages || []).indexOf(id) >= 0; });
  }

  return {
    allRostersLoaded: allRostersLoaded,
    lineupChanges: lineupChanges,
    normalize: normalize, buildIndex: buildIndex, parse: parse, lineup: lineup,
    winProbability: winProbability, adds: adds, sd: sd,
    pageSource: pageSource, yahooPlayers: yahooPlayers, mergeLists: mergeLists
  };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = LeaguePaste;
}
