# How accurately can we call a player's PPR score?

A position correction cut the Current model's average miss by 0.08 PPR. It did not halve forecast error. Keep the simulation mean for expected lineup points and inspect the typical score when the objective is minimizing absolute error.

## Paired 2026 results

The comparison uses 1,805 active, rostered player-games across Weeks 1–14 with the same player, position, actual and Sleeper estimate in all four archives. Mean absolute error (MAE) is in full PPR points. A positive reduction favors the candidate. The target for Current was 2.94.

| Estimate | Original MAE | Candidate MAE | Reduction | 95% weekly bootstrap interval | Within 5 before → after |
|---|---:|---:|---:|---:|---:|
| Current, median correction | 5.872 | 5.791 | 1.37% | 0.59 to 2.25% | 50.3 → 51.8% |
| Game events, blended median | 5.855 | 5.782 | 1.26% | 0.60 to 1.97% | 51.1 → 52.5% |
| Current with 20% independent baseline and median correction | 5.872 | 5.799 | 1.23% | 0.23 to 2.29% | 50.3 → 53.3% |

Sleeper MAE was 5.852 and Independent was 6.035. Game events' adjusted score beat Sleeper by only 0.070. Its root mean squared error rose from 7.424 to 7.473. Current's rose from 7.408 to 7.468. This matters when a large miss can swing a matchup. The bootstrap resamples entire weeks 10,000 times, with all models evaluated on the same draws. Fourteen weeks and several candidate comparisons limit certainty. These intervals do not adjust for multiple comparisons or repeated players across weeks.

| Position | Games | Current MAE | Typical MAE |
|---|---:|---:|---:|
| QB | 192 | 6.42 | 6.39 |
| RB | 512 | 5.96 | 5.88 |
| WR | 591 | 6.38 | 6.29 |
| TE | 218 | 5.41 | 5.28 |
| K | 142 | 4.55 | 4.53 |
| DST | 150 | 4.80 | 4.69 |

In 493 same-roster, same-position starter versus bench comparisons within five Sleeper points, Current picked the higher score 58.4% of the time, identical after the adjustment. This is expected because both players receive the same offset. Game events moved from 59.2% to 59.8%, but dipped from 55.8% to 55.2% in 2025. Sleeper scored 58.2% and Independent 54.6% in 2026. Comparisons are correlated, ignore tied outcomes, give half credit for tied predictions and do not reconstruct lineup legality or IR status at kickoff.

## What limits accuracy?

- In 89.1% of these games, actual scoring was outside the span of the four original forecasts. Even picking the nearest value anywhere inside that span after the game gives 4.75 MAE. This limits pure averaging. It is not a lower bound on a new model.
- Replacing only Sleeper's projected touchdown components with actual touchdowns, with hindsight, still leaves 3.99 MAE. This diagnostic is never used for forecasting.
- A standalone Independent adjustment fitted on 2024 improved about 0.12% across 1,973 active rostered 2026 games through Week 15, with a 95% interval of −0.23 to +0.47%. Its root mean squared error worsened. We retained the original Independent forecast.
- One, three and five-game workloads, snaps, air yards, red-zone targets, carries and projected components provided no convincing additional advantage over a position offset in 2025. The independent 10+ probability recalibration moved 2026 Brier score from 0.21824 to 0.21803. The app retains the raw simulation probability.

## Confidence and interval width

Ranges are for a single player's outcome. The bootstrap intervals above describe estimated error reduction across many games. Increasing the number of simulations only reduces numerical noise.

| 2026 replay | Active games | 80% coverage | Average width | Interval score, lower is better |
|---|---:|---:|---:|---:|
| Independent | 1,973 | 77.39 → 80.94% | 17.76 → 18.95 | 26.10 → 26.04 |
| Current | 3,537 | 79.87 → 78.94% | 16.05 → 15.72 | 22.67 → 22.15 |
| Game events | 3,537 | 81.14% | 15.83 | 21.89 |

Independent pools earlier errors to adjust the endpoints each week. The estimated coverage improved by widening the range. Current's experimental position and forecast-band method improved interval score but moved coverage away from 80%, so the main range stays unchanged. The score charges the width plus ten times the distance outside the range. The local player details show the extra Independent range and typical scores for the other two models on qualifying default pregame scenarios. The estimates do not replace saved forecasts, simulated probabilities or lineup rankings.

## Reproduction and limitations

Use the private data directory with the matching historical stats, projections, matchups, context-replay.csv, independent-backtest.csv and independent-walk.csv. Run `python precision.py` and `python -m unittest` with SIM_DATA configured. Run `python volume_lab.py` for the separate workload experiment. The analysis writes paired CSVs and summary JSON files into SIM_DATA. The week-specific precision.json contains aggregate offsets and the active interval correction. Restart the local app to load it.

We developed the point adjustments using 2024 and 2025, then tested on 2026. The corrections use position median errors shrunk toward the global median with 100 pseudo-observations. Current uses its own mean. Game events uses 75% simulated mean and 25% weekly Sleeper baseline before correction. Interval models refit only on earlier weeks. The underlying historical engines had previously been evaluated on these seasons. The archived Current and Game events replay uses 1,500 draws per player-game and a four-point minimum projection, while the independent replay uses 100,000 draws. This is a retrospective comparison with active-player filtering and potentially revised lines, not a prospective 100,000-draw test of all models. Historical live injury, weather, prop and inactive-player scenarios are unverified. For a stronger test, freeze availability, expected workloads, line movement, source timestamps and alternative estimates at kickoff, then score on new untouched weeks.
