# Week 16 validation summary

## Independent model revision

All 33 tests passed. For every matched active player-game, 100,000 simulated outcomes used earlier-week errors only. Full-PPR mean absolute errors are lower when better. The independent model is experimental and the established model remains the default.

| Sample | Player-games | Independent | Sleeper | Central 80% coverage |
|---|---:|---:|---:|---:|
| All | 3,799 | 5.994 | 5.842 | 77.2% |
| 2025 W1–17 | 1,826 | 6.012 | 5.894 | 77.0% |
| 2026 W1–15 | 1,973 | 5.977 | 5.794 | 77.4% |
| QB | 405 | 6.393 | 6.283 | 78.3% |
| RB | 1,069 | 6.259 | 5.999 | 76.3% |
| WR | 1,257 | 6.499 | 6.333 | 78.2% |
| TE | 456 | 5.427 | 5.409 | 76.8% |
| K | 292 | 4.470 | 4.457 | 78.1% |
| DST | 320 | 4.815 | 4.713 | 74.7% |

The independent 10+ PPR Brier score was 0.220. Sleeper is a point forecast, so only absolute error is paired. This sample includes early-season players and K/DST. It differs from the earlier usage-only sample. Historical rosters, participation and archived lines can contain information unavailable at lineup lock. Development included inspecting these weeks. The backtest excludes optional props, live scores, live weather and injury scenarios. Historical replacement estimates used 87 cases and averaged +4.48 PPR and +4.03 carries after shrinkage. Their future accuracy is unverified. The 50,000-draw records below predate this release.


## Context revision

27 tests passed. All 286 recorded team scores matched to the cent. On the December 24 16:36 ET injury snapshot, Charbonnet was out. In 50,000 seeded draws each, benchmark / game-event means were Wilson 12.67 / 12.54, Wallace 10.94 / 10.96 and Bigsby 9.37 / 9.72 full PPR. Forcing Charbonnet fully active reduced Wilson to 7.28 / 7.12. The staged private package reproduced all player means from the running app in both scenarios.

Across 12,411 active player-weeks the benchmark mean absolute error moved from 5.1013 to 5.1009 and event error from 5.1070 to 5.1079. RB-only error moved from 5.2355 to 5.2336 and 5.2435 to 5.2498 respectively. These changes provide no clear evidence of better predictive accuracy. Historical injury tags, practice participation, depth and kickoff forecasts were unavailable. The comparison tests the replayable parts only.

| Schedule | Games | Benchmark Brier / log loss | Events Brier / log loss | Prior points for | Coin |
|---|---:|---:|---:|---:|---:|
| 2025 actual | 64 | 0.2160 / 0.6237 | 0.2240 / 0.6413 | 0.2246 / 0.6420 | 0.2500 / 0.6931 |
| 2024 synthetic | 70 | 0.2460 / 0.6913 | 0.2476 / 0.6937 | 0.2369 / 0.6664 | 0.2500 / 0.6931 |

## Earlier model archive

The 2026 snapshot contains 10 teams. Regular-season records and all seeds are final. Four teams remain in contention. The 50,000-draw run is reproducible, but the required second real historical league season is missing. Treat the saved simulations as provisional.

## Scoring replay

All 150 team-weeks in 2026 through Week 15 and all 136 in 2025 through Week 17 matched Sleeper to the cent, including byes. Fourteen tests passed. This verifies recorded scores, not projection quality.

Local regular-season history spans 1999–2026 with 163,097 player-game rows. Every one of the 153 current roster entries has history from at least one source. Sleeper comparisons use Weeks 1–17 of 2023–25 and through Week 15 of 2026 where available. The local snapshot ends during Week 14. Across 21,314 paired QB, RB, WR and TE rows, 20,102 matched raw generic PPR and 21,266 matched after applying the current league rules. These counts exclude K and DST. Use ppr_points for current-format comparisons.

## Weekly backtests

Every analytical season uses the same full-PPR scale. Rescoring under current kicking rules changed 101 of 136 team totals in 2025. The official audit is separate. Smaller values are better. Each cell shows Brier score followed by log loss.

| Season | Games | Simulation | Coin flip | Prior points for |
|---|---:|---:|---:|---:|
| 2025 actual league | 64 | 0.2156 / 0.6225 | 0.2500 / 0.6931 | 0.2246 / 0.6420 |
| 2024 synthetic schedule | 70 | 0.2462 / 0.6914 | 0.2500 / 0.6931 | 0.2369 / 0.6664 |

The model won on both measures in 2025. The points-for baseline won on both in the proxy. The advantage is unproven across real seasons. See calibration.png and backtest.csv in the data directory. An actual 2024 predecessor ID or league export is required to replace the proxy.

## Simulation outputs

teams.csv lists roster numbers, the complete seed distribution, playoff qualification, regular-season wins, expected remaining wins, weekly win probabilities and title probabilities. Each estimate includes its Monte Carlo standard error. The current snapshot fixes qualification, wins and seeds, so those uncertainties are zero. The two possible Week 17 games are the championship and third-place game.

All seven sensitivity cases tied at zero effect on playoff qualification because the field is locked. For one example roster, the absolute title sensitivity ranked from largest to smallest was wider score errors, removing the market adjustment and removing correlations (tie), removing in-game injuries, halving injury-tag risk, independent weekly player errors and perfect manager decisions. The last several are small enough that ordering may be unstable. See sensitivity.csv for every roster.

## Second-generation comparison

21 tests passed, including the existing full league replay. Both engines used the same sample of 12,411 active player-weeks across 48 weeks. Lower errors are better. The league backtest uses the actual 2025 matchups under fixed PPR scoring. The synthetic 2024 schedule remains a proxy.

| Metric | Current | Game events |
|---|---:|---:|
| Player mean absolute error | 5.101 | 5.107 |
| Distribution error (CRPS) | 3.598 | 3.576 |
| Middle 80% covered | 80.5% | 80.9% |
| Close start/sit accuracy | 60.2% | 60.0% |
| 2025 league Brier score | 0.2156 | 0.2263 |
| 2025 league log loss | 0.6225 | 0.6463 |
| Synthetic 2024 Brier score | 0.2462 | 0.2475 |

Sleeper alone averaged 5.115 points of error. The challenger improved overall distribution error but lost on close choices and league win probabilities. The current model remains the default. Individual position interval corrections also had mixed results on 2026, so the main range remains unadjusted. The event mode is available for examining assumptions and individual game paths.

## V3 prospective comparison baseline

Using 2026 Weeks 1–14, 1,308 matched RB/WR/TE player-games and 1,296 eligible starter-versus-bench comparisons, the following results use full PPR. Lower MAE is better. The same player may occur in several comparisons.

| Forecast | Mean absolute error | Correct start/sit comparisons |
|---|---:|---:|
| Typical V2 | 5.957 | 869 |
| Adjusted Sleeper | 5.963 | 870 |
| Typical | 5.979 | 862 |
| V3 | 5.999 | 869 |
| Optimized | 6.004 | 871 |
| Sleeper | 6.063 | 868 |
| Game Events | 6.064 | 867 |
| Enhanced | 6.066 | 869 |
| Current | 6.072 | 867 |
| Independent | 6.276 | 824 |

V3 improved over raw Sleeper by 0.064 points on average. A paired 95% weekly bootstrap interval for that improvement was −0.012 to +0.131. This is inconclusive. On a six-position sample of 1,792 with shared forecasts, V2 scored 5.790 MAE, V3 5.817 and Sleeper 5.868. The all-position sample excludes predictions missing from the comparison models. The primary table uses the smaller set where all ten models can be scored.

The five-point disagreement threshold flagged 164 of the 1,308 skill-position games. V3 missed by 7.04 points on average in flagged games and 5.85 elsewhere. The range covered 54.1% of active scores against a 60% target. Treat the flag as a reason to inspect role uncertainty. It does not tell you which model is right.

Across the broader set of 843 qualifying RB performances through Week 15, the workload model missed by 8.06 offensive snaps, 4.04 carries and 1.53 targets on average when those statistics were available. Aggregate gains do not imply accurate predictions for every backfield change. No post-kickoff model estimate is counted as a live forecast.

### V4 decision experiment

2026 Weeks 1–14, 1,296 non-tied legal swaps and 130 team-weeks. The ranker trained on 1,460 prior-season pairs with penalties chosen by forward validation. All submitted team totals in the replay matched reconstructed full-PPR scores. Each row below independently changes one side's eligible skill starters while keeping its opponent's actual lineup. Gains are relative to the submitted lineup. Wins count tied margins as half.

| Strategy | Correct swaps | PPR gain per team-week | Wins |
|---|---:|---:|---:|
| Submitted | — | 0 | 62 |
| Sleeper | 868 | 1.210 | 67 |
| V2 | 869 | 1.472 | 68 |
| V3 | 869 | 1.248 | 67 |
| V4 direct picks | 870 | 1.441 | 68 |
| V4 matchup scenarios | — | 1.432 | 68 |
| Average of V2 and V3 | 874 | 1.545 | 68 |
| V2 with workload adjustment | 878 | 1.031 | 68 |
| V2 with workload and disagreement adjustment | 873 | 1.295 | 68 |

The direct ranker improved one lineup and worsened one versus V2. Its paired 95% week-bootstrap interval for extra PPR was −0.131 to +0.036. Pair Brier was 0.20948 versus 0.20950 for V2 using the same logistic slope. Across 506 matched RB games, the five-way carry share Brier was 0.675 versus 0.809 using constant prior-season frequencies. Lower is better. Better workload estimates have yet to show a reliable matchup gain.

The matchup replay draws 100,000 samples per candidate, independently, with a normal margin for remaining slots centered on their archived projections and seven points of standard deviation per slot. It searches complete legal combinations. The live app compares one slot with correlated draws and current availability. The replay cannot validate the exact live probabilities. The sample uses known appearances, submitted starters, archived inputs with incomplete timing guarantees, and no staggered locks. It has been examined during previous experiments. Opposing sides and multiple swaps are dependent. These are retrospective comparisons, not additional season wins.

V4 reversed just five V2 decisions and got three of them right. Among 311 swaps separated by less than two V2 points, V4 picked 167 correctly, V2 picked 166 and Sleeper picked 165. On 294 pairs with at least one player showing a five-point spread across the seven baseline forecasts in hybrid_lab, Sleeper picked 222 correctly, V4 picked 221 and V2 picked 220.

### Hybrid forecast study, 2026 through Week 15

Keep V2 as the main conditional PPR estimate. Test the adaptive blend prospectively before replacing it. The earlier-season selection and the exploratory adaptive update are distinct experiments.

| Forecast | All 3,988 games MAE | Roster 197 games MAE | Correct swaps out of 1,296 | Gain over submitted PPR per team-week | Replay wins |
|---|---:|---:|---:|---:|---:|
| Sleeper | 5.0579 | 6.0904 | 868 | 1.210 | 67 |
| V2 | 4.9646 | 5.9044 | 869 | 1.472 | 68 |
| V3 | 4.9907 | 5.9321 | 869 | 1.248 | 67 |
| Equal V2 and V3 | 4.9728 | 5.9168 | 874 | 1.545 | 68 |
| Position blend selected on 2025 | 4.9669 | 5.8882 | 870 | 1.702 | 68 |
| Adaptive blend | 4.9634 | 5.9038 | 872 | 1.467 | 68 |
| V2 with V4 breaking one-point ties | — | — | 870 | 1.441 | 68 |

All-position columns cover matched QB, RB, WR, TE, K and DEF games with recorded appearances and shared forecasts. The decision columns use the separate common 1,308 skill-player games in Weeks 1–14 and 130 eligible team-weeks. The same historical roster, appearance and opponent assumptions as the V4 replay apply. Submitted PPR was reconciled before lineup evaluation. V4 ranks choices and has no standalone PPR error.

The adaptive blend reduced mean absolute error by 0.0944 PPR versus Sleeper and 0.0012 versus V2. Paired 95% intervals from 5,000 week resamples were 0.0618 to 0.1273 and −0.0019 to 0.0044 respectively. V2 landed within three PPR on 40.7% of games versus 40.4% for adaptive. For larger misses, Sleeper had lower root mean squared error at 6.484 versus 6.562 for adaptive and 6.568 for V2. The position blend improved roster MAE in eight of 15 weeks but fell behind by 0.0114 PPR when excluding its five biggest gains. No interval adjusts for trying multiple approaches.

To reproduce after the prior V2, V3, hybrid_lab and V4 research runs, use the research environment and run `python hybrid_final.py` followed by `python hybrid_review.py`. Outputs in SIM_DATA include hybrid-choice.json for the selection, hybrid-final.csv for retrospective scores and hybrid-review.json for errors, lineup metrics and next-week weights. Live artifacts are untouched.

The library uses 20 forecasts including V2, Sleeper, regularized models, quantiles, position corrections, CatBoost, XGBoost, LightGBM and tree ensembles. Each year's base fits use earlier seasons. V2 configurations previously used 2025 for tuning. Rolling 2025 folds beginning in Weeks 6, 10 and 14 compared 18 constrained blends and three baselines. The selected blend fits nonnegative weights summing to one by position, with a penalty toward global weights. The later adaptive experiment starts each position at 60% V2, 15% Sleeper, 12.5% V3 and 12.5% position blend. Before each week it multiplies those priors by exp(−0.08 × cumulative absolute error) and normalizes. Only completed earlier weeks contribute. This is exploratory because 2026 results informed the research direction. Historical timestamps are incomplete and previously examined weeks are not an untouched prospective test.

### V5 full-PPR forecast

The scoring criterion was mean absolute error in league full PPR on shared player-games. V5 ranked first across all six positions, on the roster subset, and on the full shared RB/WR/TE sample. The same result did not hold in the late RB/WR/TE subset.

| Sample | Player-games | Sleeper | V2 | Adaptive | V5 |
|---|---:|---:|---:|---:|---:|
| Weeks 1–15 | 3,988 | 5.058 | 4.965 | 4.963 | 4.940 |
| Weeks 10–15 | 1,584 | 4.996 | 4.928 | 4.924 | 4.910 |
| Roster, Weeks 1–15 | 197 | 6.090 | 5.904 | 5.904 | 5.882 |
| Matched skill positions, Weeks 1–14 | 1,308 | 6.063 | 5.957 | 5.959 | 5.943 |

The full comparison includes 31 estimates, including an ablation without the direct market adjustment (4.955). The skill comparison covers 40 estimates, including former app models. The first nine weeks guided component adjustments. Later weeks were scored separately after fixing the formula. Prior experiments examined these seasons, timestamps are incomplete, and participation is known retrospectively. The historical test does not reproduce every late change to the live inputs. The interval for improvement over V2 was +0.003 to +0.049 PPR on the full sample, −0.010 to +0.053 in the later weeks and −0.091 to +0.133 on the roster, using paired 95% week bootstraps without multiple-testing adjustment. V5 had higher overall root mean squared error than Sleeper (6.562 vs 6.484). The middle 60% range covered 59.1% of observed scores.

On matched RB/WR/TE games in Weeks 10–14, V5 error was 5.932 versus 5.892 for the adaptive blend. Ranking by V5 alone got 861 of 1,296 full-period swaps right versus 870 for V4 and 878 for the earlier workload correction. V5 added 0.98 PPR per eligible team-week over submitted lineups compared with 1.44 for V4 and 1.47 for V2. All three gave 68 replay wins. The deployed board therefore uses V5 for typical points and retains V4 for probability comparisons. Future pregame records are the prospective check.
