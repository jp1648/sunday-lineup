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
