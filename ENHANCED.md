# Enhanced full-PPR forecasts

The results below document the first release. See [the expanded sportsbook replay](PROPS.md) for the newer data and comparison.

Choose **Enhanced** above Player projections and expand a player. The five signed adjustments are pregame points relative to Current. The sum is capped at ±3 PPR before availability and simulation. If the player has no context record, the app keeps Current. The original default remains in place because performance was mixed. No lineup changes are sent to Sleeper.

## Retrospective comparison

Mean absolute error in PPR points on matching active player-games. Lower is better.

| Weeks | Games | Current | Enhanced | Game events | Independent | Sleeper |
|---|---:|---:|---:|---:|---:|---:|
| 2025 W1–17 | 1,816 | 5.9030 | 5.9095 | 5.8716 | 6.0226 | 5.9084 |
| 2026 W1–14 | 1,805 | 5.8619 | 5.8590 | 5.8555 | 6.0349 | 5.8523 |

The estimated reduction in error relative to Current was −0.11% in 2025 (95% interval −0.38% to +0.17%) and +0.05% in 2026 (−0.21% to +0.33%). Neither season establishes a gain. The 50% target would require about 2.93 points in 2026. The 10,000 paired bootstrap samples resample weeks within a season. Limited weeks, repeated players and model selection make these intervals approximate.

| Season | 10+ PPR Brier, Current → Enhanced | 80% coverage | Mean width in PPR | Interval score |
|---|---:|---:|---:|---:|
| 2025 | 0.2131 → 0.2127 | 74.8% → 75.0% | 16.92 → 17.11 | 26.37 → 26.28 |
| 2026 | 0.2116 → 0.2112 | 73.9% → 74.4% | 16.69 → 16.86 | 25.66 → 25.59 |

Lower Brier and interval scores are better. Coverage improved slightly as the ranges widened. Both still miss the intended 80%. The interval score charges the width plus ten times the distance outside either endpoint. Increasing the draw count reduces Monte Carlo noise, with little effect on player uncertainty.

The replay matches season, week, player, position, actual score and Sleeper forecast across archives, requiring a minimum projection of 4 PPR. Current and Enhanced use 100,000 shared marginal draws per player-game, with position-specific gamma errors and an early-exit hazard. Independent uses its archived 100,000 draws and Game events uses its archived 1,500. Sleeper is a point forecast. Comparisons exclude live updates, weather overrides, manual scenarios and uncertain playing time. The player-level check does not validate joint lineup odds, missed games or counterfactual transfers. Team identity and active appearances come from historical records. Earlier experiments examined these seasons, so a prospective test is still needed.

## Which adjustments helped?

Isolated mean changes added to archived Current, before the 100,000-draw replay. These diagnostics use the older 1,500-draw baseline for consistency with the training residuals. They hold other changes at zero and do not measure the script variance.

| Season | Current | Market | Receiving role | Practice | Defense and OL | Script |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 5.9055 | 5.9043 | 5.9142 | 5.9076 | 5.9051 | 5.9051 |
| 2026 | 5.8715 | 5.8581 | 5.8720 | 5.8711 | 5.8807 | 5.8724 |

The clearest lead is the market data. On 235 matched player-games in Weeks 2 and 3 of 2026, the prop correction alone lowered error from 5.737 to 5.659. Two weeks are insufficient to infer a stable edge. Defensive adjustments hurt 2026 performance. Keep the comparison visible until multiple new weeks accrue.

## Inputs and limits

1. **Markets.** Archived game totals, spreads and implied totals may reflect closing values and lack reliable quote times. Player props use the median of each book's latest eligible pre-kickoff line. A quarter of the comparable PPR difference from Sleeper is added after clipping the difference to ±6. Rush attempts are excluded when rushing yards are available. Source [PropLine (prop-line.com)](https://huggingface.co/datasets/propline/graded-player-props-sample), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extract was normalized, time-filtered and aggregated. It supplies 14,944 observations across 10 books, with no ongoing sportsbook feed. Optional Sleeper Picks are separate and off by default.
2. **Receiving opportunity.** Prior one- and five-game target shares, snap rates and prior-season on-field pass participation inform expected opportunity. No verified charted routes were available. Timestamped route observations replace snap share when supplied. This substitution needs validation. Pass participation is aggregated from FTN via nflverse under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
3. **Injuries.** Same-week observations require timestamps before kickoff. No matched 2025 or 2026 archive cases qualified. Prior-week reports covered 322 and 365 cases respectively. Live context can supply practice and injury flags. The separately fitted availability experiment is research-only. The live simulator retains existing tag probabilities and manual overrides.
4. **Defense and offensive line.** Prior PFR data via nflverse informs snap-weighted coverage groups, individual yards allowed per target, pressures, blocking continuity, sacks and hits. Named personnel illustrate recent exposure. No play-specific shadow assignments are known.
5. **Game script.** Earlier second-half plays fit the relationship between score differential and pass probability. Opposing teams see opposite lead shocks with a ten-point scale. The effect applies to half the workload and is recentered. An absent teammate's transferred workload increases script sensitivity without adding the same touches twice. A 0.43 PPR carry equivalent, fixed RB share of 0.5 and capped sensitivity are assumptions. This association does not establish a causal injury effect.

The position models regress centered errors on standardized features using earlier seasons only. Inputs need at least 75 observations and nontrivial variation. Standardized values are clipped at three standard deviations. Missing values contribute zero. The ridge penalty is 4,000. Weekly cloud training refreshes inputs, game-script relationships and player adjustments with the frozen pre-2026 coefficients. It does not automatically refit those coefficients on evaluation games. Accuracy saves Enhanced when available alongside the three existing pregame estimates and reports its errors separately. Earlier locked games are never backfilled.

## Reproduction

Set SIM_DATA to the private data directory described in [PRECISION.md](PRECISION.md). Supply NFL play-by-play, snap counts, PFR weekly defensive stats, injury archives, participation, schedule and player ID files. Build per-season caches with matchup_lab.build_year and enable participation for completed seasons with FTN data. See market_lab.py and matchup_lab.py for the optional market-props.csv and route_observations.csv schemas. Then run the following from the project environment.

```sh
python enhanced.py
python context_check.py
python -m unittest
```

The first command produces season-specific fits and isolated replays. The second reruns the paired simulations and embeds the results into enhanced-fit.json and enhanced.json for staging. Keep all player-level artifacts private.
