# NFL Top 50 by Position

A daily rebuild of the Yahoo NFL full-slate top-50 rankings for QB, RB, WR, TE
and DEF, published as a static web page. GitHub Actions runs the pipeline once
a day; GitHub Pages serves the result.

Two more pages share the same projections: [My lineup](#weekly-lineup-optimizer)
starts one team's own roster each week and can be
[re-picked in the browser](#changing-the-roster-on-the-page) for a roster you
edit there, and the
[Showdown lineup lab](#showdown-lineup-lab) is an interactive single-game
optimizer that runs its Monte Carlo in your browser.

The pipeline started as the Colab notebook `Yahoo_Top25_Position_Rankings_v1.ipynb`
and has since diverged in the role and projection layers — see
[How this maps to the notebook](#how-this-maps-to-the-notebook).

## What it does

Each run:

1. Pulls the Yahoo DFS feed for one thing only: each player's salary, the
   games they are priced in, and the single-game salary caps.
2. Pulls [Sleeper](https://docs.sleeper.com)'s public, keyless API: `/state/nfl`
   for the season and week, `/players/nfl` for every player's team, depth-chart
   slot and order and injury designation, and
   `/projections/nfl/regular/{season}/{week}` for the weekly projection.
3. Joins each priced Yahoo player to Sleeper — by Yahoo's own player id, which
   Sleeper carries as `yahoo_id`, then by name, team and position.
4. Takes each player's mean from Sleeper's half-PPR projection (the scoring Yahoo
   DFS uses), removes anyone Sleeper does not project this week, then ranks every
   priced player by projected fantasy points.
5. Writes JSON and CSV into `site/data/` and deploys `site/` to Pages.

Projection priority is: manual override → Sleeper + ESPN + CBS mean →
Sleeper + ESPN blend (CBS unreachable) → Sleeper alone (ESPN unreachable).

### ESPN second opinion

`pipeline/espn.py` pulls ESPN's keyless weekly projections and injury status and
blends them into Sleeper's mean (`ESPN_WEIGHT`, default 0.5). ESPN's OUT/IR
status zeroes a player Sleeper still projects; when ESPN rules out a team's
Sleeper depth-1 player, his teammates at that position take ESPN's number alone
for the week, since Sleeper's backup lines predate the news. Each run logs
"ESPN: out", "ESPN only (starter out)" and "sources disagree" lists, and the
lineup rows carry `sleeper_mean` and `espn_mean`. The weight is not fitted yet;
the archived ESPN rows make that possible after a few weeks.

### Three-source mean (Sleeper, ESPN, CBS)

Every projected player's mean is the equal-weight mean of the sources that
list him: Sleeper, ESPN, and CBS Sports (`pipeline/cbs.py`, keyless weekly
tables) rescaled to Sleeper per position, because CBS standard scoring is not
Yahoo half-PPR. Overrides: ESPN "out" stays at zero (called out for review if
CBS still projects him); a backup promoted on starter-out news while Sleeper is
still >20% off ESPN, or a player only ESPN projects, takes the mean of ESPN and
CBS. Sleeper/ESPN disagreements are listed with a CBS verdict in each Actions
job summary (your roster first). If CBS fails the Sleeper + ESPN blend
publishes; if ESPN fails, Sleeper alone.

Why equal weights: on 2026 weeks 1-9 (1,752 player-weeks) no single source beat
another, and only the three-way mean beat Sleeper reliably (MAE 4.70 vs 4.80,
95% CI of the gain -0.15 to -0.06; also better on held-out later weeks).
Per-position source picks overfit and lost out of sample, so there are none.
`tools/evaluate_sources.py` reruns this every Tuesday (`source_quality.yml`)
and writes `site/data/source_quality.json`. It selects the latest capture with
all three feeds before each game's kickoff. Refetched forecasts are grouped
separately because their pregame timing cannot be verified.

### Market column (display only)

With `MARKET_DISPLAY=1` (set in `daily.yml`) the lineup page shows a Market
column beside Proj FP: market-implied half-PPR points from Bovada and Underdog
player props (`pipeline/market.py`, the pre-`e4a6d21` engine restored
unchanged), plus a compact line of the posted props, e.g.
`Ru 56.5 · Rec 2.5 · RecYd 12.5 · TD 39%`. Lines are de-vigged, each stat's
mean is fitted across main and alternate lines (Weibull for yards, Poisson for
counts), and the means are summed with Yahoo weights. `~` marks a stat priced
only by alternates or a TD-only estimate; amber marks a gap of at least 2.5
points and 25% from the projection; `—` means the books do not price him.

The rankings page carries the same reference as a Market column beside Proj FP
(`market_fp`, `market_quality`, `market_props` in each ranking and pool row,
and `Market FP`/`Market quality`/`Market props` in the CSV). `run_synced.py`
copies it from the lineup step's kickoff-matched join, so the feeds are fetched
once per build; it is sortable but never changes a projection or a rank.

It never feeds the optimizer. On 2026 week 1 (142 player-weeks) adding it to
the three-source mean changed MAE by +0.018 (95% CI -0.035 to +0.071): the
market agrees with Sleeper and ESPN too closely to add information, though it
had the smallest bias. Feed failures leave the column blank and are noted in
the run log. The weekly source-quality workflow also writes
`model/market_evaluation.json`. It compares the published projection, Market,
and their 50/50 average on the same player-games. Both forecasts must be
captured before kickoff. Touchdown-only estimates are graded separately, and
older snapshots without a capture time for Market are omitted.

### Game-day reruns and kickoff locks

`daily.yml` refreshes twice daily (14:23 and 21:37 UTC, each with a backup that runs only if the primary has not landed), and reruns after each kickoff window's inactive lists. A rerun reads
the last published `latest.json`; any player whose kickoff has passed keeps
the slot (or bench spot) it gave him, and only players yet to play are
re-optimized. The browser lineup editor carries forward the slots of players
who have already kicked off, including after a page reload in the same week.
Its objective menu changes how open slots are filled. The P25 and P90
objectives sum the player percentiles, and the published lineup has a separate
simulated range for the total. Kickers borrow their team's kickoff, since Yahoo
does not price them. The QB/kicker residual check can be reproduced with
`python tools/calibrate_game_correlations.py --qb-k --seasons 2016-2025`.
The 2024–2025 holdout estimate was 0.040 across 1,013 pairs (approximate 95%
interval −0.021 to 0.102), so the live band still assumes zero kicker correlation.
Each build retries three times before giving up, and a failed build
publishes nothing, so the last good snapshot stays live. Yahoo
FPPG is no longer read or shown. The frozen
salary-position-depth regression in `model/salary_projection.json` is kept only
for the historical backtests, where no archived Sleeper projection exists.

`pipeline/sleeper.py` owns every Sleeper call. The ~5MB `/players/nfl` dump is
cached in `sleeper_cache/` and reused for 24 hours, and each workflow restores
that cache by UTC date, so it is pulled at most once a day as Sleeper asks. The
projection endpoints are undocumented and may change shape, so both shapes seen
in the wild are accepted. Sleeper's `week` can still name the finished week for
a day after Yahoo opens the next slate, so the run fetches that week and the next
and keeps whichever projects more of the slate's teams.

### Role, depth and mean are three different things

A depth chart is not one ordered list per position. A team in three-receiver
personnel publishes three parallel starting spots, and Sleeper encodes them as
separate `depth_chart_position` slots (`LWR`, `RWR`, `SWR`), each with its own
`depth_chart_order`. Flattening that into WR1 → WR2 → WR3 → WR4 turns three
starters into a starter and two deep reserves.

So the pipeline keeps them apart:

| Column | What it is | What it drives |
| --- | --- | --- |
| `Role_Tier` / `Role_Label` | rank *within the player's own Sleeper slot*: starter, rotation, backup, reserve, specialist (a fullback) | the backup-QB filter, the page's role column |
| `Depth_Rank` | flat opportunity rank within team and position: role tier first, then Sleeper projection; package slots (FB) last | the fitted coefficients of variation, scoreless rates and pair correlations |
| `Projected_FP` | Sleeper's half-PPR projection | everything downstream |

### Injuries are Sleeper's call

There is no injury filter of our own. Sleeper folds injury news into its
projection: a player it does not expect to play projects at zero (or is missing
from the week), and his backup's projection rises. So availability is one test —
does Sleeper project him above zero — and a player who fails it is left out
with the reason `no Sleeper projection`. Sleeper's injury designation
(Questionable, Out, IR…) is carried to the pages for display only.

The depth chart is used as Sleeper publishes it, with one exception: only one
quarterback plays and Sleeper's projection names him, so quarterbacks are
ordered by projection. A backup starting for an injured QB1 is therefore the
tier-1 starter, keyed to starter volatility and kept by the backup-QB filter,
even before the chart moves. `AVAILABILITY_OVERRIDES` still keeps or drops a
named player outright.

### Editing depth on the pages

The lineup page's **Depth** column and the `D1`–`D6` picker beside each player in
the Showdown lab's pool let you change a player's depth rank in the browser.
Moving a player shifts the teammates between his old and new spot by one, the
way moving a name on a depth chart does. Sleeper's projection does not depend on
depth, so an edit leaves the mean alone and changes the fitted volatility:

| Page | What a depth edit re-runs |
| --- | --- |
| Rankings | nothing — the mean is Sleeper's, so there is nothing to re-rank; depth is shown, not edited |
| My lineup | the P25/P90 band, then re-picks the lineup |
| Showdown lab | the CV and scoreless rate handed to the in-browser optimizer; the mean and the latent correlation matrix stay as published |

`site/depth-model.js` reads the fitted CV and scoreless-rate tables from
`site/data/depth_model.json`; regenerate that file with
`python tools/export_depth_model.py` after refitting. Edits stay in that
browser, are tied to one published snapshot, and never change what the workflow
publishes. Manual overrides and players the run already removed (Out, injured
reserve, unconfirmed backup QBs) cannot be changed or brought back there.

### Spread pricing page (`ats.html`)

A guide to the current week: the likeliest covers and winning margins on Kalshi,
beside what they cost. **Research, not betting advice**; it does not claim to beat
the market. A game leaves the page at kickoff. Code: `pipeline/spread_pricing.py`,
which prices each line from the market:

1. **Margin.** The margin at which nflverse's `spread_line` is fair at its own
   two prices with the bookmaker's cut removed (-110 both ways if unlisted). A
   model may move it by `w * (model - margin)`. `w` is the slope of
   (result - line) on (model - line) over finished games, and stays 0 until its
   whole 99% interval is above zero. The box-score composite's estimate is
   -0.16 (-0.43 to 0.12, 1,055 games, 2023 to 2026 week 16), so its weight is 0.
2. **Key numbers.** A Student t curve around that margin is reweighted by how often
   each absolute margin occurred in finished games since 2015 (`FIT_FROM`).
   Results used to land further from the line (standard deviation 13.6 points in
   2001-2014, 12.7 since), so older games made the curve too wide. Starting in
   2015 beat starting in 2001 in 8 of the 9 seasons from 2018 (log loss -0.0005
   +/- 0.0003); the last three seasons alone did no better. Key numbers beat the
   same curve without them at the closing line and at every tested line up to 3
   points either side. Counting favourite and underdog margins separately did not
   improve log loss (0.0000 +/- 0.0002), so it is not used.

   Results bunch closer to the line, and stretch further at the ends, than a
   normal curve allows: sides a normal curve gave 65-75% covered 1.3 +/- 1.0
   points more often than it said. The t curve's width and tails are fitted
   together by likelihood. Priced from earlier seasons only (2017-2026, 2,621
   games), its log loss was lower than the normal curve's on lines within 7 points
   (by 0.00012 +/- 0.00013), lines 8 to 14 points off (0.00012 +/- 0.00035) and
   Kalshi's winning margins (0.0010 +/- 0.0011). The same held in 2006-2016, fitted
   from 2001: 0.00004 +/- 0.00003, 0.00013 +/- 0.00010 and 0.0004 +/- 0.0003.
   Narrowing the normal curve instead fits lines near the spread but not the ends:
   its 80% range held 78.8% of results.

   Every build saves predicted against actual rates, from the favourite's side, in
   `latest.json` (`calibration`). They miss most for 3-4 point favourites laying 3
   more points, who covered 3.3 points less often than predicted.
3. **Price.** A side is a pick only if its expected value at the offered price
   is above zero. At the market's own line and price that cannot happen while
   `w` is 0, so "no pick" is normal. A Kalshi contract pays $1, so its
   break-even is its price plus the standard taker fee, `0.07 * p * (1 - p)`
   (before Kalshi rounds an order's fee up). `pipeline/kalshi.py` saves Kalshi's open
   spread prices at each build (its API refuses requests from other sites' pages,
   so the browser cannot load them live). The ledger
   keeps each game's best edge within 3 points of the line. Picks go to the ledger and CSV, not the page.
   nflverse does not say when a line was set, so a stale line can look like value.

Each game freezes at the last publish before kickoff and is appended once to
`site/data/ats/pricing_ledger.jsonl`, even if the page has moved to the next
week. A row's `fit_from` is the first season behind its chances (2001 if missing)
and `curve` is their shape (normal if missing). A failure in this step leaves only
this page stale.

Playoff games are priced and logged like any other, but past covers, the key
numbers and recent form count the regular season only. Kalshi lists playoff
spreads in the same series.

**Most probable covers and margins.** Pick 60, 70 or 80%, and each side shows the
Kalshi line on sale that reaches it with the fewest points, up to 14 points from
the spread, with its chance and cost. Chances count as rounded to a whole percent.
Beside them is the likeliest of Kalshi's six winning margins. A game's card adds
the middle half of margins (25th to 75th percentile) and the game's best price,
which is often an unlikely cover. Every build tests these claims, each season
priced from earlier ones (`calibration.guide`). Over 2017-2026:

| The page says | It said, on average | It happened |
|---|---|---|
| 60-70% cover | 65.1% | 65.4% |
| 70-80% cover | 75.2% | 75.5% |
| 80-90% cover | 84.5% | 84.8% |
| Likeliest winning margin | 26.8% | 28.2% |
| Middle half of margins | 53.0% | 53.0% |

A likelier cover only means more points, and they cost more. At the spread itself
every game is close to 50-50, because the chance starts from the market line.

**Every line near the spread.** Every Kalshi spread within 7 points of the line, with
the chance from steps 1 and 2, the cost, and the gap between them. Under the
chance: how often teams in the same spot covered, meaning exactly the same
closing line, as favourite or underdog, in regular seasons since 2001. Home and
away are pooled because the line already prices the venue, and splitting them
predicted worse (log loss 0.690 against 0.686).

The gap uses the chance because past covers predict worse. Pricing every half
point within 7 of the line from earlier seasons (2006-2026, 4,837 games at lines
with 50 or more past ones, both starting in 2001, with the earlier normal curve),
past covers had the higher log loss (by 0.0037 +/- 0.0016).
Where they sat 3 or more points above the chance they said 57.0%, the chance said
51.6% and 49.2% covered; 3 or more below, 43.2%, 48.0% and 47.3%. As a correction
to the chance they earn no weight (-0.13, 99% interval -0.49 to 0.24). In the 2026
week 10-16 replay, each game's best price by past rate won 41 of 103 with 51.3
needed, and each side's biggest positive gap by past rate won 27 of 73 with 36.3
needed.

A cell turns green, and is named in the line above the games, when the gap is at
least 4 points. That is about where a price should start to pay. The lines this
page saved for 78 games (one look a day, November 24 to December 31, 2026) were
priced again and compared with where Kalshi closed: it moved 0.39 +/- 0.24 of the
way toward the chance, so after the fee and the bid-ask spread (2.4 cents) a gap
breaks even near 4. Prices with a gap of 1 or more closed 0.1 +/- 1.3 cents above
their cost (89 prices), and none had a gap of 3. Lines saved before December 30 had
no odds, so -110 was assumed, which blurs the gaps. The largest miss in
`calibration` cannot set the bar: if the chances were exactly right, luck alone
would give a worst miss of about 4.4. Past covers used to be part of the rule. They
were dropped because they add nothing to the chance and would have blocked a real
4 point gap about half the time or more at most spreads.

In a one-off replay of 91 games from 2026 weeks 11-17, at the last hourly price
before kickoff, none of 1,964 prices had a gap of 4; the largest was 2.3. A smaller
positive gap is not a signal: those 81 prices paid back 4.6 +/- 14.0 cents a
contract less than they cost, and 72 of them were on sides under 50%. The heat map
shades the chance, palest at 20% and strongest at 80%, on one scale for every game.

**Winning margins.** Under each ladder, Kalshi's ranges ("CIN by 7 to 14") with the
chance from the same curve, and how many past games at the same closing line landed
in each. The chance had the lower log loss here too (by 0.0025 +/- 0.0013 over
2018-2026). A comparison only: these have not been tested against old prices, are
not saved to the ledger and never change a pick. If Kalshi has no ranges for a game,
the table is left out.

**Recent form.** `pipeline/team_form.py` averages each team's in-game
win probability over the season to date (nflverse play-by-play, half-life four
games, at least three games). It says how a team's past games went, not how likely
it is to win the next one, so the page calls it "Avg in-game win prob." It is
context and never changes a price: over
2006-2026 the team with the better figure covered 50.1% of 4,427 games, and 48.3%
when the difference was in the largest third. The same average of final margin
minus closing spread is shown too: over 2001-2026 the better team covered 49.7%
of about 5,450 games, and 47.5% (+/- 2.3) in the largest third.

**Kalshi replay (not on the page).** `tools/build_kalshi_replay.py` replays
finished games from Kalshi's archive (last hourly quote before kickoff, key
numbers from earlier seasons) into `site/data/ats/kalshi_replay_2026.jsonl`, the
source of the week 10-16 figures above; that file still uses key numbers from 2001
and a normal curve.
Frozen games still keep their best Kalshi price in the ledger, but the page no
longer shows a record of either.

**Retired.** Until this version the page compared the box-score composite's
margin, through a fixed 3/5/7/13 map, with the line. The map was dropped because
its gain came from 2023-2026 only: the same map on the spread alone covered
49.8% in 2001-2022. Its live picks stay in `ledger.jsonl`;
`ledger_recovered.jsonl` holds PIT @ JAX (2026 week 14), a loss published before
kickoff that the old code dropped when the week rolled over before the next
publish. The Sleeper points model's rows are in `ledger_sleeper_points_2026.jsonl`.

The composite (`pipeline/boxscore_composite.py`, ported from
`NFL_C_B_MODEL.ipynb`) still runs through `boxscore_composite.yml` and exports
`site/data/boxscore/latest.json`, which now only supplies the model weight.
Its recipe is frozen in `site/data/boxscore/frozen_recipe_2026.json`.
`pipeline/ats_research.py` keeps the retired page's code: the Sleeper + QB blend
and the source evaluation use its helpers.

### Sleeper + QB blend (research tool, not on the site)

`tools/build_sleeper_qb_blend.py` builds a second margin model for research:
the retired Sleeper points model's margin blended with a QB-aware efficiency
margin. **It has no demonstrated edge and is not betting advice.** Against
closing lines from 2023 to 2026 week 11 it covers 50.6% (break-even 52.4%),
and its win probabilities were worse than the market's in 2024 and 2025
(better in 2026, within noise). The model lives in
`pipeline/sleeper_qb_blend.py`; every number for a game uses only games
before that game's week.

1. **Sleeper margin.** Each team's top QB1/RB2/WR3/TE1 Sleeper half-PPR
   projections (offense) and its DEF projection; team points = const + a x
   own offense + b x opponent DEF, a ridge fit on earlier seasons only, with
   no home-field term.
2. **QB margin.** Two opponent-adjusted Kalman filters over nflverse weekly
   team stats from 2005: pass EPA per dropback = league + starting QB +
   offense + opposing defense, and rush EPA per carry = league + offense +
   opposing defense. QB ratings follow the player across seasons and teams
   (95% carried over each off-season); a QB never seen starts at -0.10 EPA
   per dropback. Settings were tuned once on 2006-2021 and are frozen in the
   module. Team points = OLS on expected pass and rush EPA, fitted on earlier
   seasons.
3. **Blend.** margin = c + w1 x Sleeper + w2 x QB, refitted every week on all
   earlier games from 2022 (latest: 1.25 + 0.65 x Sleeper + 0.57 x QB). The
   intercept restores home field.
4. **Calibration.** P(home win) = logistic(a + b x margin / 10), refitted
   every week on earlier games (latest a = -0.08, b = 1.42).

Picks: home when the margin beats `spread_line`, a tie to the favourite (the
retired ATS page's rule); the fixed 3/5/7/13 map is scored as well. The moneyline
checks remove the vig from closing moneylines and report log loss, Brier
score and value-bet ROI at EV thresholds of 0, 3% and 5%.

Caveats: a played game's starter is nflverse's recorded starter, the actual
one, so the backtest is a best case for what was known before kickoff.
Sleeper's past weeks are fetched as Sleeper serves them now. Team pass EPA
credits relief QBs' plays to the starter. Only QB changes are modelled, not
other injuries.

```bash
python tools/build_sleeper_qb_blend.py                      # backtest + next week's board
python tools/build_sleeper_qb_blend.py --qb NYJ="Tyrod Taylor" --qb KC="Patrick Mahomes"
```

For a game not yet played the starter is `--qb TEAM=Name` if given, else the
team's highest-projected QB in that week's Sleeper projections (Sleeper
projects inactive and benched QBs near zero), else its most recent starter; a
name not seen before starts at the new-QB prior. `games.csv` records which
source each starter came from.

**Live tracking (rest of 2026).** The **Sleeper + QB blend** workflow
(`sleeper_qb_blend.yml`) runs `--track` daily and before every game window
(Thursday, Saturday, three Sunday windows, Monday) and commits
`model/sleeper_qb_blend/`. Each run keeps the latest pregame row per game in
`live_pending.json`; the first run after kickoff appends the last row captured
before kickoff to the append-only `ledger.jsonl` (margin, P(home), starters
and their source, line and no-vig market at capture, blend weights), so a
delayed run cannot change a frozen pick. `report.json`'s `live` block grades
the ledger against the line at capture and the closing line, with winners
and moneyline log loss and Brier score against the market. Tracking started
with the 2026 week 12 Monday game, and the workflow stops itself after
2027-01-15. It writes `model/sleeper_qb_blend/report.json` (settings,
latest fit, backtest by season, the upcoming board) and
`model/sleeper_qb_blend/games.csv` (every game from 2022 with both input
margins, the blend, P(home), line, no-vig market probability, pick and
result). Completed Sleeper weeks and completed seasons' nflverse team stats are
cached in `backtest_cache/sleeper_qb_blend/`, and each nflverse download is
retried on its own. The first run downloads nflverse data from 2005 and takes a couple
of minutes.

To run the composite by hand (the first run downloads play-by-play, injury,
roster and snap data from 2019 and takes a while; later runs reuse the cache):

```bash
python tools/build_boxscore_composite.py
python pipeline/boxscore_composite.py --self-test   # the notebook's offline checks
```

## Setup (one time)

1. **Enable Pages.** Settings → Pages → *Build and deployment* → Source:
   **GitHub Actions**. This one is unavoidably manual: `configure-pages`
   supports an `enablement: true` flag that would do it, but `GITHUB_TOKEN`
   is refused the create call with *Resource not accessible by integration*,
   so the workflow cannot turn Pages on for itself. Until this is set, the
   build still runs and still commits data — it just fails at the deploy
   step and nothing is served.
2. **Allow Actions to write.** Settings → Actions → General → *Workflow
   permissions* → **Read and write permissions**. The daily job commits each
   run's data back to `main` so the archive accumulates.
3. **Run it once.** Actions → *Daily rankings* → *Run workflow*. Until the
   first run finishes the page shows a "waiting for the first run" state
   rather than stale or fabricated numbers.

The site then lives at <https://dave356w.github.io/-nfl-top25-rankings/>.

No secrets or API keys are needed. Every feed the pipeline reads is public;
the optional [Yahoo league page](#yahoo-league-page) is the one exception.

## Schedule

`.github/workflows/daily.yml` refreshes all three pages at **13:00 and 21:00
UTC daily**, plus **15:30 UTC Sunday**. The afternoon refresh also covers
Wednesday, Monday and other evening games. GitHub can delay scheduled jobs;
these times are approximate. This workflow also runs on relevant code pushes.

`Weekly lineup` and `Showdown models` remain available for manual runs with
their respective inputs. Every workflow runs `run_synced.py`, preparing the
feeds once and publishing Rankings, My lineup and Showdown with one
`snapshot_id`. Scheduled refreshes are centralized to avoid duplicate runs.

`.github/workflows/kalshi_refresh.yml` keeps only `ats.html` fresh on game days.
GitHub skipped most half-hourly starts (3 in the first 23 hours), so one start
now covers many refreshes: a run that finds a kickoff within 12 hours stays on
watch (`tools/kalshi_watch.sh`), refreshes every 30 minutes from 6 hours out and
again 7 minutes before each kickoff, and starts its successor before GitHub's 6
hour limit. If Kalshi or nflverse is down, it leaves the page alone and tries
again. Run it by hand to refresh once at any time.

## Layout

```
pipeline/notebook.py        the notebook's code, one module, cell banners intact
pipeline/showdown.py        exports one single-game model per game
run_daily.py                entry point: rankings -> site/data/*
lineup_optimizer.py         the weekly lineup tool (see below)
run_lineup.py               entry point: lineup -> site/data/lineup/*
run_synced.py               workflow entry point: one slate -> all three pages
run_showdown.py             entry point: showdown models -> site/data/showdown/*
lineup_roster.json          the team the lineup is picked from
site/index.html             the rankings page (no build step, no dependencies)
site/lineup.html            the lineup page
site/lineup-picker.js       the slot rules, re-run in the browser when you edit the roster
site/showdown.html          the showdown lab
site/showdown-worker.js     the optimizer that runs in the visitor's browser
site/data/latest.json       what the rankings page reads
site/data/lineup/latest.json  what the lineup page reads
site/data/lineup/pool.json    the players the page's roster editor can add
site/data/showdown/index.json one entry per game, plus one file per game
site/data/history/          one archived JSON + CSV per run date
tools/                      offline calibration scripts (see below)
tests/                      shape tests for every published payload
```

Three pages, three workflow entry points, one Pages site: all workflows publish
`site/data/latest.*`, `site/data/lineup/*` and `site/data/showdown/*` together.
All deploy the whole `site/` directory; deploys share one concurrency group.

## Running it locally

```bash
pip install -r requirements.txt
python run_synced.py --top-n 25
python -m http.server -d site 8000    # then open http://localhost:8000
```

`--positions QB,RB,WR` limits what gets published. The run needs outbound
network access to Yahoo and `api.sleeper.app`.
`run_lineup.py` builds the lineup page the same way — see
[Running it](#running-it) — and `run_showdown.py` builds the showdown models:

```bash
python run_showdown.py --max-games 1        # one game, for a quick look
python run_showdown.py --no-optimize        # models only, no reference run
```

Those standalone entry points are local diagnostics. Use `run_synced.py` for
publication; `--showdown-no-optimize` skips only the reference simulation while
still exporting shared models. If no game produces a usable pool at all, the
synchronized run publishes an empty Showdown index and removes stale game files
without blocking the other pages.

Tests do not need the network, and cover both optimizers as well as the
published JSON:

```bash
python -m unittest discover -s tests -v
```

Node is optional but worth having: `tests/test_showdown.py` uses it to drive
`site/showdown-worker.js` and check the browser optimizer against the Python
pipeline. Without Node those tests skip.

### Historical Showdown backtest

Yahoo's undocumented read-only DFS endpoints retain completed single-game
series, their exact salary pools and settled Yahoo points. The backtester joins
those immutable contest fields to nflverse schedules, weekly rosters and player
games; it deliberately ignores Yahoo's historical `team`, FPPG, projection and
status fields because Yahoo can replace them with the player's current metadata.

Run a small smoke test first (`--end` is exclusive):

```bash
python tools/backtest_showdown.py \
  --start 2024-01-28 --end 2024-01-29 --max-slates 1 \
  --simulations 2000 --entries 1 \
  --output backtest_output/2024-01-28.json
```

Remove `--max-slates` for a full interval. Raw Yahoo responses are cached as
deterministic gzip JSON under `backtest_cache/yahoo`, and the report records
unresolved identities, historical-team sources, the selected lineup, its
settled score, and regret to Yahoo's best submitted lineup.

This is a walk-forward test of the salary-position-depth projection. Yahoo's
settled points are the scoring authority, while independently
computed nflverse offensive points are reported as a cross-source audit. The
current CV and correlation constants are reused, so a strict parameter backtest
must additionally freeze or refit those constants before each test season.

To grade the exact model saved before kickoff instead of rebuilding historical
features with the current backtester, use the immutable projection archive:

```bash
python tools/grade_archived_showdown.py \
  --snapshot-id 2026-09-22T17:31:01Z \
  --nflverse-fallback \
  --output backtest_output/showdown-2026-09-22.json
```

The report never pools the two provenance classes. A portfolio present in the
snapshot is `published_forward`. If the page lacked a salary cap before kickoff,
the tool may add the immutable cap from Yahoo's completed series and rerun the
saved browser model; that result is
`reconstructed_from_pregame_snapshot`. Missing settled identities are skipped,
not converted to zero. The completed Yahoo endpoint must expose the series before
the report can be produced. A reconstruction uses the archived simulation count
unless `--reconstruct-simulations` is explicitly supplied for a smoke test.
When `--nflverse-fallback` is enabled, Yahoo settled points remain primary.
If Yahoo has not exposed the completed series, nflverse weekly player stats are
used to reconstruct offensive Yahoo points and play-by-play is used for DEF
scoring, including Yahoo's points-allowed exclusions. These rows are labeled
`nflverse_reconstructed`. A missing weekly player row is left unmatched rather
than treated as a played zero, and nflverse cannot reconstruct a portfolio whose
salary cap was absent from the pregame archive.

## Failure behaviour

If any feed fails hard, `run_synced.py` writes neither page and exits non-zero.
The previously published page stays live rather than being replaced by a
half-built one, and the failure shows up as a red run in the Actions tab.

A Sleeper failure is a hard failure: without it there is no projection, depth
or injury status, so nothing is published and the last run stays live.

Availability is deliberately asymmetric. A priced player Sleeper has no
confident match for is treated as **unavailable**, because an unknown status is
exactly the case where assuming "probably fine" eventually puts an ineligible
player in a submitted lineup; name anyone you know is playing in
`AVAILABILITY_OVERRIDES` (and give him a `PROJECTION_OVERRIDES` value). If
Sleeper matches less of the priced skill pool than
`Settings.sleeper_min_match_rate` (75%), the run refuses to publish rather than
ranking a slate on the strength of a name-matching bug.

## Showdown lineup lab

`site/showdown.html` builds Yahoo single-game Showdown lineups in the browser
from the published projections. It asks four things: the **game**, the
**contest** (head-to-head or tournament), the number of **entries**, and — only
for a game Yahoo has not priced yet — the **salary cap**. A collapsed
*Advanced* section holds the two exposure limits and an accuracy setting
(*Quick*, *Standard*, or the default *Full*, which repeats the published run's scenario and
candidate counts). The player list lets you leave players out and edit depth
(see [Editing depth on the pages](#editing-depth-on-the-pages)). The result is a
four-number summary, one sentence on how the entries were chosen, and the
entries themselves.

**Rules for every entry, both contests:**

1. Every lineup comes from the run's own enumeration, so the salary cap,
   Yahoo's roster rules, the position limits, your exclusions and your depth
   edits always hold.
2. Tournament exposure defaults to **1 / 1**, so each player or Superstar may
   appear in every entry. Head-to-head retains 0.75 / 0.25. Custom limits round
   down with a minimum of one appearance.
3. There is no limit on how many players two entries share. The only repeat
   that is refused is an exact one: the same five players with the same
   Superstar. The same five with a different Superstar is a different entry.

When the limits cannot fill every entry, the page shows the entries that fit
and says how many that was, instead of refusing.

Entries are picked one at a time, best first, but a pick must leave room to
fill the rest: a lineup that would use up a player's or Superstar's last
allowed appearance is taken only if the remaining entries can still be built
without them. Without that check, the best five players under each of their
own Superstar turns would use up their 75% and strand the later entries.

**Head-to-head** (default 3 entries, up to 50) values each entry by its own
expected points, so the best set is a small integer program: choose the
entries with the highest total expected points under the exposure limits,
filling as many as the limits allow. The page solves it exactly with
[HiGHS](https://highs.dev/) compiled to WebAssembly, vendored unmodified in
`site/vendor/highs/` (highs-js 1.15.3, MIT). The program covers the 5,000
best-projected pairs plus the one-at-a-time picks below, so it is never worse
than those. On the September 2026 slates a pool of 5,000 reached the same
proven optimum as 20,000 for 3, 7, 20 and 50 entries on all 16 games, each in
under a second, and beat one-at-a-time picking by up to 6% of total projection
at 3 entries (ATL vs GB: 203.9 against 192.4) and about 1% at 50. When the
solver cannot load, the page falls back to one-at-a-time picks from every
legal pair and says so. Only the entries taken are simulated.

Each contest's opponent plays one of the 100 highest-projected lineups from the
**whole** pool — a player you leave out is still available to them. The summary
shows expected wins (the sum of each entry's win chance), the win rate per
entry, the chance every entry loses, and the chance of a winning record; entries
share one game, so the last two carry how often they win and lose together. The
opponent model is not calibrated to real Yahoo head-to-heads.

**Tournament** (default 20 entries, up to 150) uses the same shared-scenario
coverage selection the daily run publishes — each entry is the one that adds
the most to your best score across the simulated games — under the rules above
rather than the daily run's overlap and exposure caps. Entries the daily run
also chose are marked *also published*. A final pass then swaps an entry out
for an unused lineup whenever that raises the average best score over the
selection draws, for at most 1.5 seconds. On the same slates it raised the
held-out best score by 0 to 0.16 points: one-at-a-time selection is already
close for this objective. An exact solve of the tournament objective needs a
variable per candidate per simulated game (about 50 million) and is not
attempted.

**What runs where.** `run_synced.py` fetches Yahoo and Sleeper's projections,
depth, roster and injury data once for all three pages; `pipeline/showdown.py` reuses
those means, builds the fitted coefficients of variation and publishes the
PSD-repaired latent correlation matrix for each game — about 7 KB for a
36-player pool. `site/showdown-worker.js` draws the scenarios, enumerates every
Yahoo-valid roster, screens and scores them and builds the entries. Its single
entry point is `solve(request)`: the page sends only the visitor's choices, and
`engineOptions` fills every other setting from the published run, so the page
never mirrors the engine's knobs. Changing games cancels a running solve and
late responses are ignored; changing any setting clears the old result; a game
file from a different snapshot than the index is refused.

The worker still carries the selection objectives and construction quotas the
page no longer offers, because `tools/reconstruct_archived_showdown.js` replays
archived runs with their saved settings and `tests/test_showdown.py` checks the
worker against the Python pipeline on the same payload.

Two properties of the model make the browser half cheap:

* Excluding a player is a principal submatrix of a PSD matrix, which is still
  PSD — so there is no eigensolver and no PSD repair in the JavaScript.
* Because of that the scenarios are never redrawn on an exclusion. They are
  drawn once per pool; a control change only re-decides which lineups are legal.

**Speed.** Scoring a lineup against a scenario is five multiply-adds. A
Standard solve (10,000 scenarios) takes about 1 to 3 seconds for head-to-head
(3 to 50 entries) and 6 for a 20-entry tournament on a 27-player pool; *Full* at 20,000 scenarios on a
36-player pool takes about 14 seconds.

**Why your numbers differ from the published run.** The page seeds its own
generator, so simulated figures land within Monte Carlo error of the published
ones. Everything analytic — salary, expected points, the analytic standard
deviation, the count of valid rosters — matches exactly. At twenty entries the
tournament portfolio is seed-sensitive, so an entry marked *also published*,
chosen by two independent scenario sets, is one the ranking genuinely prefers.

## Weekly lineup optimizer

`lineup_optimizer.py` answers a different question from the rankings page: not
*who are the best 25 players at this position*, but *which of my players should
I start this week*. It has its own page at
[`/lineup.html`](https://dave356w.github.io/-nfl-top25-rankings/lineup.html) and
its own workflow. The workflow prepares the daily pipeline once and derives
both pages from that exact final player frame.

Each run:

1. Pulls the Yahoo DFS feed for the week's salary, opponent and kickoff.
2. Takes every player's mean, depth and injury status from Sleeper — the same
   projection the rankings and Showdown pages use.
3. Benches anyone Sleeper does not project this week (ruled out or on a bye).
4. Fills `QB / RB / RB / WR / WR / TE / K / DEF` plus one RB/WR/TE flex and publishes
   starters, bench and a review note per player.

Sleeper projects every game, so kickers (which the DFS feed does not price) and
a rostered player whose game Yahoo omits — a Monday-only slate, say — get the
same kind of projection as everyone else instead of reading as a zero. The page
shows the source of every row.

`Floor_P25` and `Ceiling_P90` come from a lognormal band around the mean, using
depth-calibrated coefficients of variation (`CALIBRATED_CV`; kickers use
`KICKER_CV`). Depth widens the band but never moves Sleeper's mean.

### Setting your team

`lineup_roster.json` is the roster the lineup is picked from — edit that (or
paste in what the page's editor hands you), not the Python:

```json
{ "roster": [ { "Name": "Dak Prescott", "Position": "QB" } ] }
```

Positions are `QB`, `RB`, `WR`, `TE`, `K`, `DEF`. Yahoo's season-long roster API needs
OAuth, so the team is typed in rather than fetched. Everything else lives in the
constants at the top of `lineup_optimizer.py`:

| Setting | What it does |
| --- | --- |
| `STARTING_POSITIONS`, `FLEX_ELIGIBLE` | your league's slots |
| `LINEUP_OBJECTIVE` | `FP` (mean, the default), `Floor_P25`, or `Ceiling_P90` |
| `EXCLUDED_PLAYERS` | `None` prompts for benchings; a list (even empty) skips the prompt |
| `MANUAL_DEPTH_OVERRIDES` | override a stale depth chart |
| `AUTO_EXCLUDE_REPORTED_OUT` | bench anyone Sleeper does not project this week |
| `POOL_LIMITS` | how many players per position the page's roster editor can add from |

### Changing the roster on the page

The published lineup answers the question for one roster. **Edit roster** on the
page asks it again for a different one — a waiver add, a drop, a benching an
hour before kickoff — without waiting for the next scheduled run:

- **Add** anyone from `site/data/lineup/pool.json`, the week's best players at
  each slot, priced by the same run that published the lineup. `POOL_LIMITS` in
  `lineup_optimizer.py` sets how deep it goes.
- **Drop** a player, or **bench** one so the optimizer has to fill his slot from
  somewhere else. The run's own benchings — anyone Sleeper does not project —
  start out applied, and can be undone.
- The lineup, the totals and the CSV button all switch to the edited roster, and
  a badge in the status bar says the lineup on screen is no longer the published
  one.

Re-picking happens in `site/lineup-picker.js`, which runs the same slot rules
`lineup_optimizer.optimize` runs. `tests/test_lineup_picker.py` drives that
JavaScript from Node against the Python optimizer on the same rows, so the two
cannot drift into disagreement.

Edits live in the browser's `localStorage`, not in the repo, so they change what
you see and not what the workflow builds. A roster change survives the next run;
a benching expires with the run it was made against, because it was a call about
one week's kickoff. **Copy roster JSON** hands back a `lineup_roster.json` —
commit that and the scheduled run picks from it too.

### Running it

```bash
pip install -r requirements.txt
python run_synced.py                        # publish rankings + lineup together
python run_lineup.py                        # standalone lineup-only diagnostic
python lineup_optimizer.py                  # or print a lineup in the terminal
python lineup_optimizer.py --self-test      # offline checks, no network
```

`run_synced.py` is what all three workflows run. It stamps
`data/latest.json`, `data/lineup/latest.json`, `data/lineup/pool.json`, the
Showdown index and every Showdown game with
one `snapshot_id`, verifies every overlapping player has the same projected FP,
then writes the files. `run_lineup.py` remains available for lineup-only local
diagnostics. A failed add-player pool is non-fatal: the page loses its add list,
says why, and still drops and benches.

Sleeper's projection is **half-PPR**. Check a close call against your league's
scoring, and check the injury news yourself — a run's injury status is only as
current as its Sleeper pull.

## Yahoo league page

[`/league.html`](https://dave356w.github.io/-nfl-top25-rankings/league.html)
reads your Yahoo season-long league and projects the week with the same
numbers every other page uses:

- **My matchup**: your team against this week's opponent, both as the lineups
  are set in Yahoo and at each roster's best possible lineup, with a win
  probability (independent normal totals, spreads from the depth-calibrated
  ranges) beside Yahoo's own projection.
- **Lineup changes**: start/sit moves from your set lineup to the best one.
- **Waiver & free-agent adds**: every available player (Yahoo `status=A`,
  free agents and waivers, deepest at RB/WR) is tried in your roster against
  every drop; anyone who raises your best lineup's projection is listed with the
  drop that costs least. Ties drop the least-rostered player, and a drop of a
  widely rostered player is flagged, because a one-week projection cannot see
  later weeks.
- **All matchups** and **best available** by position.

`pipeline/yahoo_league.py` fetches (settings, teams, scoreboard, every roster,
available players, ownership and this week's points); `pipeline/league.py`
projects each player through `lineup_optimizer.build_roster`, matched by
Yahoo id via Sleeper's `yahoo_id`. Roster slots come from the league settings
(`W/R/T`, `W/R`, superflex and so on). A league that scores receptions other
than half a point gets each mean rescaled with Sleeper's projected receptions.
Once a game kicks off, a player's Yahoo points so far replace the matching
share of his projection and he is locked where he sits.

### Paste mode (no Yahoo API needed)

Yahoo now approves each app before its Fantasy API answers. Until a league is
connected, `league.html` runs on pasted rosters instead: open a team in Yahoo,
press Ctrl+A then Ctrl+C, and paste it into the page. `site/league-paste.js`
finds the players by name (full names, Yahoo's "J. Smith" form, and defenses by
their "Den - DEF" tag), prices them from `data/lineup/pool.json` and the lineup
roster, and picks each roster's best lineup with `site/lineup-picker.js`. Your
own team defaults to `lineup_roster.json`. Paste Yahoo's available-players list
for waiver suggestions, and add other matchups as you like. Pastes are kept in
the browser's `localStorage`. Lineups are each roster's best, since a pasted
page does not say who is started; projections are the site's half-PPR means.
You can also load the league's **Players** page saved from Chrome (Ctrl+S,
or Ctrl+S on its view-source tab; HTML or MHTML). Each row there carries the
owner team, waiver (`W (Dec 2)`) or free-agent status and % rostered, so a
loaded page marks who is available, fills the opponent picker with the
league's teams, and shows waiver dates on the add suggestions. A saved **team
page** is better still: it is that team's whole roster with the slot each
player is set in. Your own team page replaces `lineup_roster.json` and turns on
start/sit suggestions; its navigation names every team in the league, and once
every team's page is loaded, anyone on none of them counts as available. Each page holds
25 players; load several for more. Nothing from Yahoo is committed: it stays
in the browser. `tests/test_league_paste.py` drives the script through Node.

### Connecting the league (one time)

Yahoo's league API needs OAuth, so this is the one part of the site that needs
secrets. Without them the build skips the league and the page shows these steps.

1. Create an app at <https://developer.yahoo.com/apps/create/> with
   *Fantasy Sports: Read* and redirect URI `oob`.
2. Locally: `python tools/yahoo_auth.py --client-id <id>`, open the link,
   approve, paste the code. It prints a refresh token and your leagues.
3. Add repository secrets `YAHOO_CLIENT_ID`, `YAHOO_CLIENT_SECRET`,
   `YAHOO_REFRESH_TOKEN`, and `YAHOO_LEAGUE_ID` if you are in more than one
   NFL league.

The workflows pass these to `run_synced.py`, which writes
`site/data/league/latest.json`. A Yahoo failure never blocks the other pages:
the file then carries `status: "error"` and the page says why. The league data
(team names, rosters) is published with the site, so it is public whenever
the repository and Pages are; manager names are not included.

## How this maps to the notebook

The notebook executed every cell into a single namespace, and its functions
reach across cell boundaries for underscore-prefixed helpers as well as public
ones. `pipeline/notebook.py` therefore keeps all of that code in one module in
the original order, with a banner marking each cell, rather than splitting it
into packages — a split would need an explicit export list per cell and would
break silently the first time a private helper moved.

Two mechanical edits were made when the notebook was imported:

- the notebook's trailing `position_results = run_position_rankings(top_n=25)`
  is dropped, so importing the module defines functions without running a slate;
- the `google.colab.files.download` cell is dropped.

The synchronized daily publisher uses the showdown and lineup paths
alongside the rankings, keeping the correlation model in one place.

The model has since changed substantially here and those changes are **not** in
the notebook. To
keep a Colab copy in step, port these:

- `load_sleeper_reference` and `apply_sleeper_reference` (backed by
  `pipeline/sleeper.py`) replace the nflverse depth, roster and injury cells and
  the projection step: Sleeper supplies depth, availability and the mean
  (cells 3 and 9);
- `SAME_TEAM_RB_RB_CORR` replaces the pooled `("RB", "RB")` entry in
  `SAME_TEAM_OTHER_CORR`, with `same_team_rb_rb_correlation` called from
  `target_score_correlation` (cell 11);
- `Settings.sleeper_drop_unmatched` defaults to `True`, with
  `AVAILABILITY_OVERRIDES` and the `sleeper_min_match_rate` guard (cells 2 and 9);
- `simulate_player_outcomes` factors the latent matrix with `latent_root`
  (Cholesky) rather than an eigendecomposition. The correlation targets are
  looked up by (position, depth bucket, team), so a pool with several players
  sharing all three carries exactly degenerate eigenvalues — a typical showdown
  pool has a six-fold one — and any eigenvector basis of that eigenspace is a
  valid decomposition. The old root therefore depended on the LAPACK build and
  `random_seed` did not pin the scenario set; a Cholesky factor is unique, and
  it is the factorization `site/showdown-worker.js` already used (cell 11);
- `score_candidates_shared_scenarios` carries scores as (candidates × scenarios)
  against a pre-transposed outcomes array and accumulates the mean and standard
  deviation in float64 (cell 13). Same arithmetic, ~1.75x faster, and the
  reduction no longer depends on the array layout — which is what lets the
  browser optimizer reproduce these numbers.

`prepare_slate_pool` and `pipeline/showdown.py` are repo-only glue with no
notebook counterpart.

## Calibration

`tools/calibrate_rb_correlation.py` fits the same-team RB-RB entries from
nflverse weekly stats. It is offline work, run by hand, and the constants it
prints are pasted into `pipeline/notebook.py`; the daily build never runs it.

```bash
python tools/calibrate_rb_correlation.py --seasons 2016-2025 --emit-python
```

It reports each pair three ways: the marginal forecast-error correlation the
simulation model takes, the same correlation after projecting out the team's
non-RB production, and the correlation measured on carries + targets instead of
points. The third column is the interesting one. Two backs sharing a backfield
really are splitting a fixed pool of work — RB1/RB2 touch errors correlate
−0.082 — but touchdowns and long gains are noisy enough that only about −0.015
of that survives into fantasy scoring, and every 95% interval straddles zero.
Representing the cannibalization is the right thing to do; expecting it to
reshuffle a portfolio is not.

`tools/calibrate_game_correlations.py` does the same job for every *other* pair
in the showdown target matrix — every same-team and opposing offensive
relationship — which previously rested on asserted fits with no script behind
them.

```bash
python tools/calibrate_game_correlations.py --seasons 2016-2025
```

On 2016-2025, 51,874 player-games and 500,463 same-game pairs, the table holds
up. Same-team QB-WR measures **0.215** against a published 0.217; opposing QB-QB
measures 0.164 against 0.175; 14 of 20 relationships sit inside the 95% interval
of the measurement and no gap anywhere exceeds 0.033.

That answers a question the live pool invites. Mean absolute off-diagonal score
correlation on a published 32-player game is 0.023, and cross-player covariance
supplies only 10-15% of a lineup's variance, which looks at first like a model
treating one football game as thirty-two independent players. It is not a bug:
on the forecast-error scale the model works in, same-game fantasy errors really
are close to uncorrelated once each player's own expectation is subtracted.

Read the printed gaps as an **upper bound**. The expectation there is a lagged
eight-game rolling average, which does not know the game total, so a shootout is
a surprise to it and part of what it books as correlated error is really the
shared game environment. The salary-position-depth regression does not know the
game total either, so these estimates are appropriate residual correlations but
should not be read as evidence for inflating the table. Team
defenses are not covered: weekly player stats carry no DST scoring, so the DEF
entries still rest on their original fit.

## Caveats

These are projections, not predictions with a guarantee. Yahoo's feed and
Sleeper's projection endpoints are public but undocumented and can change shape
without notice. The fitted CVs, scoreless rates and correlations were calibrated
against the old salary-regression's forecast errors; they have not been
re-fitted against Sleeper's projections.


### Games Yahoo prices no cap for

Yahoo publishes a `singleGameSalaryCapMap` that often covers only part of the
slate — on 2026-09-10 it priced 2 of 16 games. Those 14 games used to be dropped
from the Showdown export entirely.

Nothing in the model depends on the cap. The pool, the fitted coefficients of
variation, the zero rates and the latent correlation matrix are all built from
the players alone; the cap enters only when rosters are enumerated. So a capless
game now publishes a **complete model with no reference portfolio**, `salary_cap`
is `null`, and the page collects the cap from the visitor before it will optimize.
The picker labels those games and *Build lineups* stays disabled until a
positive number is entered.

The original refusal was right about one thing and it still holds: a *guessed*
cap would silently change which lineups are legal. So nothing is guessed. The cap
is asked for, the result says it came from you rather than from Yahoo, and the
published reference run is omitted rather than invented.

This does not change the projections. Those never depended on the cap and already
covered the whole slate — the rankings page carries all 468 priced players from
all 16 games either way. What the cap unlocks is enumeration and optimization.

### Showdown roster rules

Yahoo requires five players, the salary cap, and **at least one non-DEF player
from each team**. A team defense does not satisfy that requirement.

`Settings.min_salary_used_pct` is a strategy filter, not a Yahoo rule, and defaults
to `0.0`. The best lineups in the 2026 Weeks 1-2 archive left $0, $0, $1, $1 and
$4 unused, while testing showed that a tight floor can prevent the 50% exposure
cap from completing all 20 entries on a thin slate. The candidate screen ranks
cheap weak rosters on their merits; raise the slider only deliberately.

### Showdown selection controls

Exposure shares round down to whole appearances among the requested entries.
The daily tournament run and browser tournament both default to 1 / 1 exposure.
The browser defaults to Full accuracy (the published settings: 20,000 scenarios
and a 25,000-candidate setting). Head-to-head retains 75% / 25% exposure. Custom
limits round down with a minimum of one appearance. The browser has no cap on
shared players; the server reference retains its existing overlap setting.

The daily run's position limits (QB 0-2, RB 0-2, WR 0-3, TE 0-2, DEF 0-1) and
salary floor apply on the page too; Yahoo itself imposes no position limits.
The page no longer exposes position limits, the salary floor, roster-shape
quotas, alternative selection objectives or contest-EV pricing; the worker keeps
the objectives and quotas only so archived runs can be replayed with their
saved settings.

### Default projection and portfolio process

`Settings.showdown_objective = "auto"` is the default. A single entry selects the
highest analytic expectation among eligible candidates (the screen preserves the
highest expected-points candidate). Multiple entries start with that same anchor
and greedily maximize the average best score of the selected set over shared
scenarios. Exposure and overlap caps remain enforced. This mode requires
construction quotas off; the experimental upside objective still supports them.

The first half of the draws selects the portfolio. The other half reports its
average best score, P25 and gain over the single-lineup anchor. Changing evaluation
draws cannot change selection. This checks performance within the simulation;
it does not establish historical accuracy or a probability of winning a contest.
Candidate screening and constrained greedy selection can miss a global optimum.

The simulator is a correlated **zero-hurdle** lognormal. Each marginal is an atom
at zero of fitted size plus a lognormal above it, and the correlation structure is
still a Gaussian copula, so excluding a player is still a principal submatrix and
the browser still needs no eigensolver.

Explicit participation, negative defense scores and discrete touchdowns are still
not represented. Officially reported Out players are removed before simulation;
late inactive news can still arrive after the NFLVerse snapshot.

### Zero scores

The default is now **zero-only eligible-pool calibration**, recorded in
`model/zero_score_calibration.json`. Its training game IDs, cutoff, shrinkage
strength and rates are retained in that artifact. It uses only already-settled
games with a 24-hour guard, estimates unconditional zero risk for the pregame
eligible pool, and pools deeper-role probabilities monotonically. Player means
and the legacy positive conditional distribution shape are preserved; total CV
is recalculated from the new zero probability. Python and browser depth edits
read the same exported tables. The signed-score and positive-tail refit from
the research replay remains opt-in. This default does not claim an improvement
in portfolio ROI or represent negative scores.

The original conditional-on-opportunity rates and CVs remain available as
`LEGACY_ZERO_RATE` and `LEGACY_CALIBRATED_CV` for reproducing the research below.

A mean-preserving lognormal is strictly positive, so the old simulator gave every
player a floor. Measurement says that was right for starters and badly wrong for
everyone else. Over 2016-2025, the share of games landing below each player's
modelled P25 — 25% if the model were calibrated — ran:

| | below modelled P25 | zero games |
| --- | --- | --- |
| QB1 / RB1 / WR1 / TE1 | 23% / 25% / 28% / 28% | 1-6% |
| WR3 / RB3 | 32% / 43% | 14% / 19% |
| WR4 / RB4 / QB2 | 40% / 53% / 58% | 29% / 33% / 26% |

Ceilings were fine everywhere: 85-91% of games fell below the modelled P90.

`LEGACY_ZERO_RATE` was fitted conditional on a recorded carry, target or pass
attempt. `hurdle_transform` puts an atom at the configured zero rate. Writing
`p` for that rate and `c` for the CV of the scoring part,

```
mean = (1 - p) * (m / (1 - p)) = m          CV^2 = (c^2 + p) / (1 - p)
```

The old model held total CV fixed and solved for the conditional shape. The
zero-only default instead preserves the legacy conditional shape and the mean,
then solves this identity for the new total CV.

The legacy fit dropped games with no carry, target or pass attempt from both
numerator and denominator. That is not a reliable participation test: an active
receiver can run routes without a target. The eligible-pool calibration includes
those zero outcomes without calling every zero-score player inactive.
`tools/calibrate_zero_rate.py` reproduces the table and prints both rates so the
gap is visible.

```bash
python tools/calibrate_zero_rate.py --seasons 2016-2025
```

An atom at zero breaks the closed form `score_to_lognormal_latent` used to hit a
requested correlation, so the inversion is numerical: Mehler's formula turns the
latent-to-score map into a polynomial in the latent correlation whose coefficients
depend only on `(CV, zero rate)`, and each pair is bisected against its own series.
A pool has about a dozen distinct pairs, so the coefficients are cached and the
whole inversion costs about 0.1s per game. With every rate set to zero it reduces
to the old closed form exactly, which the tests pin.

The legacy DEF zero rate was zero because its training feed lacked team-defense
scoring. The default artifact now uses settled Yahoo DEF outcomes for its zero
rate. Negative scores remain unsupported by this zero-only production model.

### Historical salary model

Rebuild `model/salary_projection.json` from archived Yahoo single-game slates
and NFLVerse history with:

```bash
python tools/build_salary_projection_model.py
```

The trainer compares linear, quadratic and cubic position-specific salary
curves, optional salary-by-depth interactions and four ridge penalties. Model
selection uses minimum MAE on the 2025 season holdout. The shipped artifact
selected a cubic curve, position-depth offsets, no depth-salary interaction and
ridge 0.1. Its 1,922-player holdout produced MAE 3.700, RMSE 5.309 and
correlation 0.696.

The corresponding team-outcome experiment is documented in
[`docs/team-outcome-model-foundation.md`](docs/team-outcome-model-foundation.md).
On the exploratory 67-game 2025 sample, the unweighted fixed-core edge showed a
useful negative/neutral/positive directional trend, but not a reliably monotonic
or calibrated win-probability relationship. It selected 41 winners versus 42
for the no-vig closing market; the strict 55-game complete-core subset tied the
market at 35. It remains a research feature, not a production game predictor.
Re-read with interval estimates, the whole of that sample's advantage over
picking the home team is three games in one edge tier. The specification for a
model that could actually settle the question — corpora, feature definitions,
walk-forward protocol, numeric promotion gates and artifact layout — is in
[`docs/team-outcome-model-plan.md`](docs/team-outcome-model-plan.md). None of
it is implemented.

### Historical component-prior gate

Run `python tools/build_component_priors.py --holdout 2025 --start 2021` to reproduce
`model/component_priors.json`. The script tunes recency weighting on earlier
seasons, then compares total Yahoo-scored point error on 2025 against a lagged
eight-appearance average. Approval requires at least 200 holdout observations and
at least 2% lower MAE. Results were QB 0.41%, RB 0.88%, WR 0.60%, TE 0.45% lower
MAE: **no position passed**. No component priors were promoted into live forecasts.
Those component priors remain disabled; the production mean is now Sleeper's
half-PPR projection.

This is a conditional-on-appearance historical-prior comparison, not a test of
the salary model or participation probabilities. Archived
pregame data is required for those comparisons. Merely changing the approval flag
in the JSON does not enable a live model; integration requires a reviewed change.

### Pregame archive and evaluation

Every synchronized publish retains a compressed immutable snapshot under
`site/data/projection_archive/` in this repository. The Pages upload excludes
that archive. Raw Yahoo payloads are
content-addressed and deduplicated. Forecasts include identity, kickoff, capture
time, final mean, role-adjusted fallback baseline, marginal percentiles, scoring
settings, code hash, the fitted model artifact, role reports and Showdown models.
Snapshots are captured conservatively after feed/role preparation; any captured
at or after kickoff is excluded from evaluation. Existing daily summaries cannot
reconstruct missing historical inputs; this archive starts with the new publisher.

Build the actuals from nflverse (Yahoo scoring; defenses from play-by-play;
games are graded once kickoff is 5 hours past), then grade:

```bash
python tools/build_actuals.py --output model/actual_results_2026.csv
python tools/evaluate_projection_archive.py \
  --actuals model/actual_results_2026.csv \
  --output model/projection_evaluation.json
```

The committed `model/actual_results_2026.csv` and
`model/projection_evaluation.json` cover 2026 weeks 1-11 (163 games, 2,750
graded player-games). Players without an nflverse weekly stat row (mostly
inactive) are omitted, not scored as zero, so the graded population leans
toward players who played.

Actuals require `game_id`, `player_key`, `actual_fp`, `realized_at_utc`. Use the
archived keys (Yahoo IDs where present); name matching is not guessed. The grader
uses one latest pregame forecast per game/player, rejects duplicate outcomes,
excludes manual overrides, and never converts an unmatched actual into zero.
Snapshots listed in `site/data/projection_archive/excluded_snapshots.json` (with
a reason) are never graded; the earlier valid forecast is graded instead. The
snapshot files themselves stay immutable.
It reports MAE, RMSE, bias, paired fallback comparison, P25/P90 coverage and the
observed zero/negative-score rate.

