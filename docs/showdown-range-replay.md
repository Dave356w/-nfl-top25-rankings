# Showdown scoring-range replay

Frozen pre-kickoff Showdown models, graded against what happened: September 10 through November 23, 2026 (Pacific), 162 games with a player model and 39 with a published tournament portfolio. Every interval below is a 95% bootstrap over whole games (2,000 resamples), because players and entries in one game share an outcome.

## Who gets graded

The first version of this replay graded only players with a row in `model/actual_results_2026.csv`, and dropped 1,570 pool players as "missing". Joining nflverse snap counts, weekly rosters and weekly stats (`tools/build_participation.py`) shows what those players were:

| Outcome | Player-games | How it is scored |
|---|---:|---|
| Stat row in the actuals file | 2,735 | as before |
| Stat row the actuals file dropped | 956 | Yahoo points from the nflverse row. The actuals file's Yahoo-to-nflverse ID bridge misses these; the name-matched rows reproduce all 2,450 rows the file does have, exactly |
| Took a snap, no stat row | 444 | 0 (played, no production) |
| No snap | 162 | 0 (did not play; an entry holding him scored 0) |
| Unknown | 8 | left out |

"As entered" is all of these, the population an entry is actually exposed to. Dropping the missing players was not neutral: they are disproportionately deep reserves, so the original population understated how often pool players score zero.

## Players

| Population | Players | Games | Actual zero | Simulated zero | Zero gap 95% CI (pts) | Inside P25–P90 | Above P90 | CRPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stat rows only (original) | 2,735 | 162 | 14.1% | 9.6% | +3.3 to +5.9 | 59.4% | 12.9% | 2.86 |
| Recovered stat rows | 956 | 162 | 24.1% | 16.1% | +5.4 to +10.8 | 52.9% | 19.0% | 2.34 |
| **As entered** | 4,297 | 162 | 28.5% | 13.0% | +14.0 to +16.9 | 54.3% | 12.5% | 2.44 |
| Played (as entered, minus no-snap) | 4,135 | 162 | 25.7% | 12.7% | +11.6 to +14.3 | 55.3% | 13.0% | 2.49 |
| As entered, earlier projections | 3,604 | 136 | 28.7% | 11.4% | +15.9 to +18.7 | 50.3% | 12.8% | 2.46 |
| **As entered, three-source mean** | 693 | 26 | 27.3% | 21.4% | +3.8 to +7.9 | 75.0% | 10.5% | 2.33 |

The nominal rates are 65% inside P25–P90 and 10% above P90. Inclusive P25–P90 coverage is inflated wherever P25 is exactly zero (24.8% of three-source players score exactly their P25), so for these players the zero gap and the P90 tail are the cleaner checks.

**The zero rate is understated in every projection era, including the current one.** The original replay reported the opposite for the three-source cohort (17.9% simulated vs 15.8% actual); that came from grading only players with a stat row. The legacy zero-rate fit required a carry, target or pass attempt (see `simulation-calibration-2026.md`), which leaves out exactly the active-but-unused players added back here.

### By position and archived depth (as entered)

Depth is the frozen model's depth, set before kickoff.

| Position and depth | All: n | Actual / simulated zero | Gap CI (pts) | Three-source: n | Actual / simulated zero | Gap CI (pts) |
|---|---:|---:|---:|---:|---:|---:|
| QB 1 | 320 | 0.3% / 1.0% | −1.1 to −0.0 | 52 | 0.0% / 0.4% | — |
| RB 1 | 322 | 1.2% / 0.4% | −0.2 to +2.1 | 52 | 1.9% / 0.2% | −0.2 to +5.6 |
| RB 2 | 299 | 10.0% / 6.7% | −0.1 to +7.3 | 47 | 6.4% / 14.0% | −14.0 to +0.6 |
| RB 3 | 240 | 51.7% / 13.8% | +31.8 to +44.4 | 43 | 58.1% / 26.3% | +19.0 to +44.7 |
| RB 4 | 99 | 67.7% / 24.9% | +33.1 to +52.8 | 20 | 65.0% / 45.2% | −0.2 to +38.2 |
| TE 1 | 320 | 7.5% / 4.1% | +0.6 to +6.2 | 52 | 5.8% / 3.0% | −3.0 to +10.4 |
| TE 2 | 310 | 40.3% / 23.7% | +10.5 to +22.6 | 52 | 25.0% / 40.9% | −27.4 to −4.4 |
| TE 3 | 260 | 66.5% / 29.4% | +30.7 to +43.2 | 47 | 68.1% / 49.5% | +8.4 to +29.2 |
| TE 4 | 129 | 81.4% / 30.1% | +44.6 to +57.5 | 19 | 89.5% / 49.5% | +25.4 to +50.5 |
| WR 1 | 322 | 3.7% / 2.6% | −0.8 to +3.2 | 52 | 3.8% / 3.7% | −3.7 to +5.9 |
| WR 2 | 322 | 8.4% / 5.3% | +0.6 to +6.1 | 52 | 9.6% / 4.9% | −3.0 to +12.4 |
| WR 3 | 277 | 27.4% / 16.6% | +5.5 to +16.2 | 50 | 22.0% / 26.0% | −14.3 to +7.3 |
| WR 4 | 295 | 46.4% / 28.6% | +11.8 to +24.3 | 51 | 47.1% / 45.6% | −12.9 to +15.9 |
| WR 5 | 202 | 60.4% / 28.5% | +24.6 to +38.9 | 37 | 73.0% / 45.7% | +13.8 to +39.4 |
| DEF 1 | 324 | 3.4% / 0.5% | +1.2 to +5.0 | 52 | 5.8% / 1.5% | −1.5 to +10.0 |

In the current cohort the clear misses are RB3, TE3, TE4 and WR5 (too few zeros) and TE2 (too many). Starters and WR2–WR4 are within noise. The current cohort is 26 games, so these are candidates for a forward test, not production constants.

## Published lineups

| Lineups | n | Games | Inside P25–P90 (95% CI) | Above P90 (95% CI) | Bias (proj − actual) | CRPS |
|---|---:|---:|---:|---:|---:|---:|
| Original (stat rows only) | 353 | 39 | 72.2% (61.8 to 82.4) | 5.7% (1.6 to 11.3) | +1.05 | 11.00 |
| As entered | 727 | 39 | 73.5% (65.4 to 81.2) | 5.2% (2.1 to 9.1) | +0.66 | 10.78 |
| As entered, earlier projections | 608 | 33 | 71.9% (62.6 to 81.2) | 5.6% (2.0 to 10.6) | +0.10 | 11.03 |
| As entered, three-source mean | 119 | 6 | 81.5% (70.8 to 90.7) | 3.4% (0.0 to 8.4) | +3.50 | 9.53 |

Lineup ranges run wide, mostly at the top: actual totals beat the simulated P90 about half as often as they should. Player ranges run the other way (12.5% above P90). Two cautions apply. These are lineups the solver picked *because* their simulated upside was high, so an over-wide P90 is partly selection. And with 39 games the intervals are broad; six games of the current cohort settle nothing.

## Correlation: same lineups, joint vs independent draws

Each player's simulated draws are shuffled independently, which keeps every player's scoring distribution exactly as it was and removes only the dependence between players.

| | Joint draws (production) | Independent draws | Difference (joint − independent), 95% CI |
|---|---:|---:|---:|
| Inside P25–P90 | 73.5% | 70.7% | +1.4 to +4.6 pts |
| Above P90 | 5.2% | 6.3% | |
| CRPS | 10.78 | 10.76 | −0.04 to +0.08 |

Correlation widens lineup ranges by a few points, but the overall scoring rule cannot tell the two apart. There is no evidence here for changing the correlation inputs. The player zero-rate errors above sit underneath both versions, so this comparison is worth repeating after those are fixed.

## The objective: published portfolio vs naive top-N

For each of 38 games with a published portfolio and a salary cap, the naive alternative enters the same number of highest-projected legal (lineup, Superstar) pairs. Both are scored on actual points. Only 12% of entries are shared.

| Per game | Published | Naive top-N | Difference, 95% CI | Games ahead (published / naive) |
|---|---:|---:|---:|---:|
| Best actual entry | 94.7 | 92.1 | +2.6 (+0.4 to +4.9) | 18 / 14 |
| Mean of the best three | 89.9 | 89.0 | +0.9 (−1.1 to +2.9) | 19 / 19 |
| Mean entry | 70.4 | 77.0 | −6.6 (−8.8 to −4.7) | 5 / 33 |
| Simulated best (model's own view) | 98.8 | 95.6 | +3.2 (+2.7 to +3.8) | 38 / 0 |

The solver gives up average score for a higher best score, as designed, and the realised gain in best score (+2.6) is close to what its own simulation promised (+3.2). This is the first test of the objective against a baseline, and it passes on best score. It is not a payout test: a higher best score only pays if it clears the contest's cash line, which this replay does not have.

## What this changes

1. Zero rates for deep reserves are the largest calibration error, in every era. The depth-specific forward test should start with RB3, TE3, TE4, WR5 and TE2.
2. Fixing the actuals file's ID bridge would put the 956 recovered stat rows back into every grader that reads it, including the market comparison.
3. Leave the correlation inputs alone; re-run the joint-vs-independent comparison after the zero rates change.

## Prospective market comparison

The forward test of the fixed 50/50 blend of the published mean and the direct market estimate starts December 12, 2026 at 12:00 a.m. Pacific, on identical pregame player-games. Besides MAE, RMSE and bias, it now reports each game's Spearman rank correlation with actual points and the error on the game's top fifth by published projection (the same players for both forecasts). The decision rule was written down before any forward data existed (`FORWARD_RULE` in `pipeline/projection_archive.py`):

- At least 30 games; until then the result is `insufficient_games`.
- **Adopt the blend** if the per-game Spearman gain has a 95% game-bootstrap interval above 0 and the MAE change interval lies below +0.05 FP.
- **Keep the projection** if the Spearman gain interval lies below 0, or the MAE change interval lies above 0.
- Otherwise, no detectable difference: keep the projection.

At roughly 10–20 games for the rest of the season, the decision will most likely come in the offseason.

## Zero-rate replay: would fitted depth rates improve the optimizer?

`tools/replay_zero_rates.js` (results in `model/research/showdown_zero_rate_replay.json`). The data is split in time at the median kickoff of the portfolio games (October 18, 2026, 5:20 p.m. Pacific):

- **Fit:** each (position, depth) group's actual zero rate, as entered, from the 90 earlier games (2,405 player-games). Depth 5 and beyond share one group, and team defenses are left alone. Each player's new rate is the group rate, shrunk toward his archived rate by n / (n + 40).
- **Hold fixed:** the projection (a mean) and the spread of non-zero scores. A higher zero rate therefore means bigger non-zero scores, and the total CV is recomputed.
- **Test:** each of the 19 later games with a published portfolio is solved twice by the page's tournament solver (full detail, default exposure, same entry count), with the archived rates and with the fitted ones.

The ship rule was set before the run: the fitted rates' best actual entry is not worse than the current one (95% CI lower bound above −1 FP), **and** the zero gap closes on the test games.

### Calibration on the later games (1,748 player-games, 72 games)

| | Simulated zero | Zero gap (actual − simulated), 95% CI | Brier score |
|---|---:|---:|---:|
| Actual | 30.2% | | |
| Archived rates | | +9.9 pts (+7.9 to +11.9) | 0.167 |
| Fitted rates | | +3.0 pts (+1.4 to +4.4) | 0.140 |

The Brier change is −0.020 to −0.036 (95% CI), so the fitted rates are clearly better calibrated out of sample. They still run low for RB3 (42.9% fitted vs 54.5% actual) and TE4 (62.6% vs 88.9%), because shrinkage pulls them toward the older, lower archived rates.

### Lineups on the later games (19 games, 20 entries each)

| Per game | Fitted | Current | Difference, 95% CI | Games ahead / behind |
|---|---:|---:|---:|---:|
| Best actual entry | 89.97 | 89.99 | −0.02 (−1.02 to +0.86) | 7 / 4 |
| Mean of the best three | 84.90 | 85.49 | −0.59 (−1.32 to +0.13) | 8 / 9 |
| Mean entry | 69.64 | 70.00 | −0.36 (−0.86 to +0.15) | 9 / 10 |

Half the entries are identical between the two portfolios, and the share of entries holding a depth-3+ skill player barely moves (19.1% → 19.2%). The optimizer's picks are mostly set by projections and salaries. Correcting the zero rates reshapes each player's range more than it changes who gets picked.

On the same games, the current lab solver beat the naive top-N by **+4.1 FP** on best actual entry (+1.4 to +7.2) and +2.5 on the mean of the best three (+0.5 to +4.3).

**Verdict: the rule says don't ship.** The best-entry interval's lower bound, −1.02, misses −1 by 0.02. That is a noise-limited "no difference", not evidence of harm, but the rule was fixed in advance and it doesn't pass. The calibration gain is real, and it would make the displayed P25–P90 ranges and player zero chances more accurate. It isn't a lever on lineup quality at this sample size.

## Production zero rates: as entered, refitted weekly

`model/zero_score_calibration.json` is now fitted from the as-entered outcomes of every settled frozen pool, 4,297 player-games in 162 games. The previous file was fitted from 586 rows in 22 games. Production keeps its own method: shrinkage toward the legacy rates (strength 20), monotone pooling by depth, and each bucket's positive-score shape held fixed with total CV recomputed. Only the training population changes (`--population as_entered`).

| Position | Depth | Previous | As entered |
|---|---:|---:|---:|
| RB | 2 | 14.0% | 9.6% |
| RB | 3 | 26.5% | 48.2% |
| RB | 4+ | 45.1% | 62.0% |
| WR | 2 | 5.0% | 8.2% |
| WR | 4+ | 45.7% | 55.3% |
| TE | 1 | 3.1% | 7.3% |
| TE | 3 | 49.6% | 63.0% |
| TE | 4+ | 49.6% | 75.8% |
| DEF | all | 1.6% | 3.2% |

Other cells moved less than 1.1 points.

Out-of-sample check, with the same method fitted only on games before October 19 and compared with the previous production file on the 72 later games (1,748 player-games): PIT variance improves from 0.096 to 0.091 (target 0.083; change interval −0.005 to −0.006), the share of scores in the lowest PIT decile falls from 15.4% to 13.7% (target 10%), and scores above P90 fall from 10.7% to 10.3%. CRPS is unchanged for players and for the published lineups. Scoring ranges widen slightly (simulated SD +0.15 FP per player).

The same split, with the lineup solver (`tools/replay_zero_rates.js --fitted <split fit> --baseline <previous file>`, results in `model/research/showdown_zero_rate_replay_production.json`), closes the test-game zero gap from +7.2 to +2.7 points (Brier change −0.011 to −0.017). On 19 later portfolio games, the best actual entry moves −0.79 FP (95% CI −2.29 to +0.52; 6 games ahead, 6 behind) and the mean of the best three moves −0.59 (−1.63 to +0.38). **This fails the pre-set ship rule** (lower bound above −1 FP). The rates are proposed for their calibration gain, with no evidence that they improve lineups and a small, unresolved risk that they cost some best-entry points.

`.github/workflows/zero_refit.yml` reruns the chain every Tuesday at 9:23 a.m. Pacific: actuals, participation, as-entered export, refit, and the page's depth table. It blocks the refit if any rate moves more than 15 points in one week or the training data shrinks (`tools/check_zero_refit.py`). It runs the full test suite and then opens a pull request with the rate table. Nothing reaches the site until that PR is merged.

## Reproduction

From the repository root:

```
python tools/build_participation.py --output model/participation_2026.csv
node tools/grade_showdown_ranges.js > ranges.json
node tools/replay_zero_rates.js > zero_rate_replay.json   # about 20 minutes
node tools/export_as_entered_outcomes.js > model/as_entered_outcomes_2026.csv
python tools/build_zero_score_calibration.py --source model/as_entered_outcomes_2026.csv --population as_entered
python tools/export_depth_model.py
```

The first command downloads nflverse snap counts, weekly rosters, weekly stats and the DynastyProcess ID table (pass `--snaps`, `--rosters`, `--stats`, `--ids` to use local copies). Without the participation file the grader falls back to stat rows only.

The grader uses the current browser worker and each frozen game's seed, simulation count, player means, depth-specific distributions and correlation inputs. It takes the latest eligible model per game for players and the latest published portfolio per game for entries, and requires the archive capture, snapshot and model-generation times to precede kickoff. Archive exclusions apply before selection. Player scores stay aligned by simulation draw when scoring a lineup, and the Superstar scores 1.5 times in both the simulation and the actual total. The output also contains every graded player, lineup and baseline game.
