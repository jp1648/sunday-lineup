# Player props and full-PPR scoring

## Results

Mean absolute error in league PPR points on matched player-games. The fixed blend uses 25%. The fitted blend selects a single coefficient in 5% steps on earlier seasons, minimizing absolute error. The 2024 sample starts training. The same evaluation seasons have been explored in earlier experiments.

| Sample | N | Sleeper | Current | Current + lines | Local | Local + lines | Fitted blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 W1–17 | 2489 | 5.586 | 5.578 | 5.555 | 5.888 | 5.585 | — |
| 2025 W1–17 | 2762 | 5.485 | 5.454 | 5.425 | 5.810 | 5.484 | 5.390 |
| 2026 W1–15 | 2863 | 5.404 | 5.399 | 5.364 | 5.706 | 5.402 | 5.325 |
| Combined matches | 8114 | 5.487 | 5.472 | 5.443 | 5.797 | 5.486 | — |
| All eligible including unmatched | 9756 | 5.352 | 5.331 | 5.307 | 5.659 | 5.400 | — |
| Dated only | 2771 | 5.376 | 5.368 | 5.337 | 5.664 | 5.380 | — |
| Original timestamps only | 581 | 5.334 | 5.317 | 5.280 | 5.503 | 5.232 | — |

The public Hard Rock sample yielded 17,550 player-market lines. Adding the fixed correction to Current on combined matches reduced absolute error by 0.53% relative to Current. The 95% week-bootstrap interval is 0.41% to 0.66%.

In 2025, the earlier seasons selected 100%. The average absolute miss fell 1.72% relative to Sleeper (95% interval 0.55% to 2.83%). Root mean squared error changed from 7.075 to 7.084.

In 2026, the earlier seasons selected 100%. The average absolute miss fell 1.45% relative to Sleeper (95% interval 0.26% to 2.65%). Root mean squared error changed from 6.912 to 6.960.

On the original multi-model cohort, using dated data in Enhanced produced 5.910 vs Sleeper 5.908 in 2025 (1,816 games) and 5.847 vs 5.852 in 2026 (1,805 games). Neither difference was conclusive. That cohort includes kickers and defenses and ends with Week 14 in 2026. The fixed Current + lines replay isolates only the market correction.

## Roster subset

Across 165 eligible 2026 roster performances, mean absolute errors were 6.076 for Sleeper, 6.005 for the 25% correction and 5.947 for the weight fitted on earlier seasons. On the 110 starts those figures were 6.405, 6.368 and 6.369. The 95% intervals for improvement include zero for both personal comparisons. On starts the fitted correction raised the fraction within five points from 46.4% to 52.7% and increased root mean squared error from 7.910 to 8.134.

## Inputs

The expanded file contains 34,743 dated book observations from 2024–26. Multiple books, opening and closing lines and unplayed matchups count separately. All sources were free to access. Historical coverage is partial. There is no continuously refreshed commercial feed.

* [GameDay Analytics Prop Finder](https://nfl.gamedayanalytics.net/prop-finder?mode=closing) lists Hard Rock Bet closes by player. The collector reads week, opponent and line from the public Log tables. It discards grades and actuals. The sample uses pages 1–21 ordered by games priced. This favors established starters. Rank ties can move between pages. No individual quote times were provided, so these are retrospective inputs only.
* [SportsDataHQ](https://sportsdatahq.com/data-packages) provided samples with capture times for 2024–26. [EndzoneAPI](https://endzoneapi.com/samples/nfl-player-props-sample.csv) provided a 2025 sample. The normalized opening and closing sample from [PropLine (prop-line.com)](https://huggingface.co/datasets/propline/graded-player-props-sample) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* [nfl-prop-data](https://github.com/mackman08/nfl-prop-data) supplied 2026 FanDuel snapshots. Git commit times serve as proxies for availability. A commit timestamp cannot verify the original quote time. The importer uses two-sided lines, unique roster matches and only timestamps before scheduled kickoff. Raw snapshots remain private.

The combined comparison uses the median of each book's last eligible dated quote per component and fills missing components from the untimed archive. Separate tests isolate dated quotes and original capture times. Only dated files feed the weekly Enhanced simulation. The optional experimental estimate learns its weight from earlier seasons, including retrospective closes.

## Scoring and evaluation

Current uses 100,000 seeded marginal draws per player-game. The fixed adjustment adds a quarter of the line minus the Sleeper estimate for each available component, expressed in PPR, with the total difference capped at ±6 before weighting. The comparison shifts the projected mean. Enhanced also models game script and other context. Its original matched cohort is reported separately. Closing lines are thresholds and need not equal expected stats.

The local calculation takes up to eight prior appearances, with 0.84 recency decay, using the NFL database export, weekly NFL data and prior Sleeper actuals for missing scoring categories. It multiplies each forecast stat by the league's full-PPR weight. A catch is worth one point, receiving and rushing yards 0.1 each, passing yards 0.04, passing TDs four and rushing or receiving TDs six. Turnovers and other scoring events use the configured league rules. Local + lines replaces only the passing, rushing and receiving yardage and catches for which a line exists. This calculation uses no Sleeper projections. The evaluation cohort still requires a Sleeper projection.

We rescored both archived projections and actual stats under the same rules, requiring agreement within half a cent. The comparison includes active QB, RB, WR and TE games with at least two earlier appearances and a Sleeper forecast of at least four. Missing lines leave the base forecast unchanged. The weekly roster and starter subsets use archived league lineups. The 2026 roster identity is available for the personal subset. Conditioning on participation and historical team identity cannot test missed games or whether the best lineup was knowable before kickoff. Historical Sleeper forecasts and game lines may have been revised. Confidence intervals resample entire season-weeks 10,000 times. They do not account for source revisions, repeated players across weeks or model selection.

## Reproduce privately

Configure SIM_DATA and NFL_DB as described in the README. Use the existing replay inputs, ID crosswalk, schedules, local NFL export, weekly stats and projections. Run the commands below after loading the agent-browser skill and follow the site's current access rules. A cached archive can be reused offline. Clear or move an older cache only if a fresh sample is desired.

```sh
python free_props.py --fetch
export AGENT_BROWSER_SESSION="$(agent-browser session id --scope worktree --prefix historical)"
python collect_closes.py 1 21
agent-browser close
python prop_replay.py
python enhanced.py
python context_check.py
python -m unittest
```

The project reads market-props-expanded.csv in preference to market-props.csv. The private directory receives prop-comparison.csv, prop-report.json and a compact prop-audit.json for the app. The weekly refresh reuses the dated file until it is refreshed. The browser collector is separate from production.
