# Showdown scoring-range replay

The December 11 replay graded 2,735 player-games in 162 games and 353 distinct published entries in 39 games. Outcomes cover September 10 through November 23, 2026 (Pacific). The archive held 341 snapshots. The outcome file contained 163 games, one of which had no eligible pre-kickoff game model.

| Population | Graded | Missing outcomes | Mean absolute error | Bias (projection minus actual) | Below P25 | Equal P25 | Below P90 | Inside P25–P90 inclusive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Players | 2,735 | 1,570 | 4.08 FP | −0.01 FP | 27.6% | 4.2% | 87.1% | 59.4% |
| Published entries | 353 | 375 | 15.55 FP | +1.05 FP | 22.1% | 0.0% | 94.3% | 72.2% |

The simulated player zero rate was 9.6% against 14.1% observed (387 exact zeros). Missing stat rows can include players with no opportunities. Both zero rates describe only matched player-games. Strict percentile comparisons and equality at P25 are separate because a point mass at zero can straddle a percentile.

The nominal P25–P90 interval covers 65% for a continuous outcome. Lineups from one game share players and outcomes. Resampling whole games 5,000 times gave a 95% bootstrap interval of 61.8%–81.8% for the observed lineup coverage. The replay evaluates the combined effects of player distributions and same-game dependence. It cannot isolate a correlation error. The sample spans several generations of pregame projections and zero-rate tables.

For the 380 matched offensive player-games explicitly using the Sleeper, ESPN and CBS mean, actual zeros were 15.8% against 17.9% simulated. Their inclusive interval covered 74.2%. Among 65 published lineups where every offensive member used that three-source mean, coverage was 73.8% across six games. The direction of the zero-rate error changes with the projection cohort.

## Players by position

| Position | Graded | Actual zero | Simulated zero | Below P25 | Equal P25 | Below P90 | MAE (FP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DEF | 324 | 3.4% | 0.5% | 27.2% | 0.0% | 91.7% | 4.01 |
| QB | 288 | 0.3% | 1.0% | 21.5% | 0.0% | 91.7% | 5.87 |
| RB | 607 | 12.0% | 7.2% | 28.5% | 4.3% | 86.8% | 4.25 |
| TE | 569 | 19.5% | 15.2% | 26.4% | 5.4% | 82.8% | 3.21 |
| WR | 947 | 20.2% | 13.5% | 29.9% | 6.1% | 86.8% | 3.98 |

## Players by position and archived depth

| Position and depth | Graded | Actual zero | Simulated zero | Below P25 | Equal P25 | Below P90 | MAE (FP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DEF 1 | 324 | 3.4% | 0.5% | 27.2% | 0.0% | 91.7% | 4.01 |
| QB 1 | 288 | 0.3% | 1.0% | 21.5% | 0.0% | 91.7% | 5.87 |
| RB 1 | 242 | 0.4% | 0.5% | 24.4% | 0.0% | 90.9% | 6.34 |
| RB 2 | 196 | 3.1% | 6.8% | 32.1% | 0.0% | 90.3% | 3.77 |
| RB 3 | 111 | 28.8% | 13.8% | 23.4% | 13.5% | 75.7% | 2.15 |
| RB 4 | 42 | 61.9% | 23.6% | 50.0% | 16.7% | 78.6% | 1.08 |
| RB 5 | 12 | 58.3% | 24.2% | 33.3% | 25.0% | 83.3% | 1.50 |
| RB 6 | 4 | 25.0% | 21.7% | 0.0% | 25.0% | 75.0% | 0.56 |
| TE 1 | 255 | 3.9% | 4.1% | 29.0% | 0.0% | 89.8% | 4.57 |
| TE 2 | 190 | 22.6% | 22.8% | 19.5% | 5.8% | 82.1% | 2.30 |
| TE 3 | 76 | 36.8% | 26.4% | 27.6% | 10.5% | 60.5% | 2.62 |
| TE 4 | 32 | 59.4% | 28.5% | 28.1% | 31.3% | 75.0% | 0.63 |
| TE 5 | 11 | 72.7% | 23.3% | 54.5% | 18.2% | 100.0% | 0.38 |
| TE 6 | 5 | 60.0% | 17.6% | 60.0% | 0.0% | 100.0% | 0.80 |
| WR 1 | 266 | 1.9% | 2.6% | 29.3% | 0.0% | 89.5% | 6.08 |
| WR 2 | 229 | 3.5% | 5.3% | 29.7% | 0.0% | 89.5% | 4.41 |
| WR 3 | 165 | 21.2% | 16.1% | 23.6% | 7.3% | 87.3% | 3.44 |
| WR 4 | 138 | 39.1% | 29.4% | 26.1% | 13.8% | 85.5% | 2.28 |
| WR 5 | 86 | 52.3% | 30.8% | 29.1% | 23.3% | 74.4% | 2.00 |
| WR 6 | 33 | 66.7% | 24.9% | 54.5% | 12.1% | 75.8% | 1.65 |
| WR 7 | 19 | 63.2% | 21.3% | 57.9% | 5.3% | 94.7% | 0.98 |
| WR 8 | 3 | 100.0% | 18.7% | 100.0% | 0.0% | 100.0% | 0.25 |
| WR 9 | 4 | 100.0% | 31.9% | 50.0% | 50.0% | 100.0% | 1.32 |
| WR 10 | 2 | 100.0% | 18.7% | 100.0% | 0.0% | 100.0% | 1.52 |
| WR 11 | 2 | 50.0% | 18.7% | 50.0% | 0.0% | 50.0% | 2.90 |

## Reproduction

Run `node tools/grade_showdown_ranges.js > ranges.json` from the repository root. The output includes source snapshot filenames, individual player scores, five-player rosters, Superstars, actuals, simulated P25/P90 and simulated zero frequencies.

The grader uses the current browser worker and each frozen game's seed, simulation count, player means, depth-specific distributions and correlation inputs. It takes the latest eligible model per game for players and the latest published portfolio per game for entries. It requires the archive capture, snapshot and model-generation times to precede kickoff. Archive exclusions apply before selection. Exact archived player identifiers join to the repository's nflverse-derived Yahoo-scoring outcomes. All five actuals must exist to grade an entry. Player scores stay aligned by simulation draw when scoring a lineup, and the Superstar receives 1.5 times their score in both the simulation and the actual total.

## Prospective market comparison

The weekly market grader compares the fixed 50/50 blend of the published mean and the direct market estimate against each component on identical pregame player-games. Forward eligibility starts December 12, 2026 at 12:00 a.m. Pacific. The output includes pooled and Tuesday-to-Monday weekly MAE, RMSE and bias. Touchdown-only estimates remain in their separate historical comparison. Review week-by-week consistency before changing production projections.
