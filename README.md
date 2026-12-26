# Sunday • Sleeper postseason simulator

This Python project uses a 2026 Week 16 full-PPR example. It reads the posted brackets and simulates the semifinal and championship weeks, including placement games. It does not edit Sleeper. The regular season and quarterfinals have finished. It cannot simulate an arbitrary preseason or another bracket format.

See [sportsbook and NFL database backtests](PROPS.md), [Enhanced forecasts and backtests](ENHANCED.md) for the optional model and [forecast precision](PRECISION.md) for supplementary player estimates.

## V5 player board

Search by player or NFL team, filter by position, or choose **Decisions** for eligible starter and backup pairs. V5 is the default conditional PPR estimate. V4 handles head-to-head decisions. The lineup simulator still runs independently. Expand a player for the calculation, role, recent games and scenario details. Accuracy defaults to V5 and compares models only on common scored forecasts. Pregame tracking never fills missing historical predictions with newer estimates. See [V5 evaluation](RESULTS.md#v5-full-ppr-forecast) for the decision to keep separate scoring and start/sit models.

## Simulation size

The app and postseason runner use `simulations` in config.toml, currently 100,000 per engine per scenario. Restart or redeploy after changes. Tests and historical replays have separate sample sizes. The app uses a fixed seed for repeatable comparisons with the same inputs. A win probability p estimated from N draws has Monte Carlo standard error sqrt(p × (1 − p) / N). The maximum at 100,000 is 0.158 percentage points. This measures simulation noise only. Earlier saved results keep their original draw counts.

## Run

This repository contains source and aggregate validation results. It excludes league data, personal settings, trained artifacts, private deployments and credentials. The dashboard and integration tests require compatible external data. Some tests exercise specific public NFL player scenarios from the example week.

Copy `config.example.toml` to `config.toml` and adjust the sample settings. Optional shortcuts take public NFL player names. Keep the configuration free of secrets because the private deployment includes it. Export the variables listed in `.env.example` as needed. Set `SLEEPER_LEAGUE_ID` to select a league when the account has several. The app never submits roster changes.

Use Python 3.12 with a virtual environment. Set SIM_DATA to a dedicated data directory. For online refresh set SLEEPER_USER privately and NFL_DB to the local sports pipeline DuckDB file. No password is used. Never share the input cache. Keep identifiers out of source control.

```sh
cp config.example.toml config.toml
python -m pip install -r requirements.txt
python -m unittest test_lineup
python data.py
python -m unittest -v
python sim.py
```

For offline CSV import skip data.py and use the existing snapshot in SIM_DATA. The final two commands run entirely offline. To use a real predecessor set PRIOR_LEAGUE_ID before downloading to a fresh data directory. This assumes compatible positions, Weeks 1–17 and the same regular-season length. The data downloader caches past weeks. Use a fresh directory for stat corrections or league changes. A live refresh after kickoff cannot reconstruct the previous information set.

## Inputs and modules

- data.py reads the [Sleeper API](https://docs.sleeper.com/), including league settings, current rosters, standings, weekly lineups and matchups, and both brackets. Weekly stats and projection routes are unofficial. CSV files named YEAR, players and YEAR-WEEK-{match,stats,projections} have one payload column of JSON objects. Match files use one row per roster with roster_id, matchup_id, players, starters, starters_points, players_points, points and custom_points. Other files have one object per file. See save and sync for the schema. Use the existing snapshot as an import template.
- performance.py reads player_game in read-only mode. history.csv is the local regular-season export, linked by unambiguous [DynastyProcess IDs](https://github.com/dynastyprocess/data). roster_history.csv adds online-only rows, including defenses. The single analytical score ppr_points prioritizes Sleeper stats scored with 2026 rules. Raw PPR columns have source-specific rules. Local kicking uses distance, PAT and miss fields. Blocks, returns and stat corrections may differ. A missing row is unknown, never evidence of zero participation.
- games.csv contains the local schedule. lines.csv uses the more recent [nflverse schedule](https://github.com/nflverse/nfldata) with home spread and total. The model needs season, week, game_type, home_team, away_team, total_line and spread_line. Both future weeks have 16 lines each. Market data is a snapshot, with no verified bookmaker or timestamp.
- config.toml contains the active format, seed and tunable assumptions. The [ppr] table fixes the current full-PPR rules for every analytical year, including projections, manager efficiency and points-for baselines. Original scoring weights from the year CSVs are used only for the official score audit. The original lineup.py remains a separate experimental weekly tool. Its scoring helper totals native stat keys times league weights.
- validation.py creates audit.csv in integer cents, backtest.csv, metrics.csv and calibration.png. sim.py runs validation and then produces teams.csv and sensitivity.csv. See RESULTS.md for interpretation.

## Modeling choices and limits

1. Ten managers start one QB, two RB, two WR, one TE, two RB/WR/TE flex, one K and one DST. Five bench slots and one IR. Full PPR, 4 per passing TD, minus one per interception, 3 per made field goal plus 0.1 per yard beyond 30, league-specific DST and special teams scoring. Historical starters are rescored with the fixed PPR rules while the original matchups are retained. Native stat keys may overlap by design. No commissioner overrides were needed.
2. Projected stat components are scored under league rules. Missing kicking buckets are approximated from attempts, makes, distance and 50+ counts. A 22-point implied team total is neutral. Multiply by one plus 0.32 times the fractional departure from neutral, reversing the opponent effect for DST. Missing lines are neutral. This may double count market information in projections.
3. Weekly position variance uses prior-season errors on active players projected for at least four points. For offense, blend individual prior-year squared errors with 24 position-level pseudo-observations. Local results are checked against native scores and native corrections take priority. No multi-year extrapolation for rookies. Missing projections make players unavailable. Very small and unprojected roles are underrepresented.
4. A Gaussian factor copula links game environment, team passing and opposing DST, plus opposite rushing and receiving factors and centered touch shares. The fixed loadings in Week.draw are heuristic. A player-specific standard normal with loading 0.22 persists across weeks. Standardized gamma quantiles use position shapes in config. Floors of minus four for DST and minus two otherwise and injury truncation shift the final mean. Player scores round to cents.
5. Injury probabilities are assumptions, sampled each week with unchanged tags. Unlisted tags default to available. No scheduled game means a bye. Exclude reserve players. Each available non-DST has 2.5% risk of a uniform fractional game and missing the following week. No waiver moves or lineup locks. Live simulations reallocate missing work as described below. Managers know sampled pregame availability. If no eligible player remains a slot scores zero. The best legal lineup uses projected points with manager-specific Gaussian ranking error. Efficiency is the prior ratio of submitted to optimal projected totals with three prior weeks at 95%, capped at one. Noise SD is 30 times inefficiency capped at six points.
6. Seeding follows [Sleeper defaults](https://support.sleeper.com/en/articles/4238872-can-i-set-tiebreakers) for equal games played. Rank by record, then points for, then points against, all descending. Abort on a complete tie. Higher seed wins a tied playoff game. Six qualify, top two receive byes, one week per round in Weeks 15–17. Posted game links determine advancement. No hypothetical reseeding or commissioner overrides.
7. Validation uses weekly roster snapshots, not guaranteed pre-lock rosters. Historical teams are linked through local game participation, with neutral factors for unmatched players. Historical injury tags and news times are unavailable. Archived projections, current player metadata and closing lines may contain later information. Historical IR status is not reconstructed. These are retrospective checks. One dual-position player is treated as WR. Each game is counted once, ties as half. Model probabilities use 3,000 draws per week. The PF baseline uses the normal CDF of prior cumulative points difference divided by weeks elapsed plus three, then by 35. PF stops updating after Week 14. Log loss uses natural logs with probabilities clipped to [0.0001,0.9999]. Calibration uses five equal-width bins.
8. The 2024 proxy drafts ten teams by a seeded snake within position using Week 1 projections and a rotating schedule over 14 weeks. Teams hold those players and start projected leaders. It uses actual NFL performances but cannot establish real manager behavior. The 2025 replay uses actual matchups including placement games. Two real prior league seasons have not been verified.
9. All simulations are batched NumPy arrays with a deterministic seed from the configuration. Monte Carlo SE is sample SD divided by the square root of draws. It measures sampling noise only. Week 17 includes the third-place matchup. Blank probabilities mean no matchup. Sensitivity varies one input at a time with common seeds across 6,000 draws per case. Small effects can be simulation noise.

## Sunday app

Double-click Open Sunday.command on macOS or run python app.py with SIM_DATA set. Visit http://127.0.0.1:8764 on the same Mac. This Week 16 snapshot is read-only. The launcher looks for the data folder by project name on the same volume. When live data is available, the app checks roster changes and refreshes projected RB workloads on a five-minute schedule while the live projections view is open. Injury overrides and lineup swaps last until reset or reload. The local server listens on loopback. Set SLEEPER_LEAGUE_ID externally for read-only lineup refresh. Keep remote access private.

Use the slot menu to hold nine starters fixed and compare every legal replacement. The opponent substitutes using simulated availability. A player you leave in the lineup scores zero if inactive. Season simulations separately assume both managers can substitute. The same seeded draws are reused for each comparison to reduce noise. The model estimates risk under each scenario, not the probability that a particular injury report is true.

usage.py fits ridge regression separately for QB, WR, RB and TE on prior seasons starting in 2023. Features include recent snaps, catches, pass attempts, carries, targets and points over the last one, two and up to five appearances. The blend defaults to 25% independent and 75% Sleeper when three prior games are available, otherwise all Sleeper. The opponent adjustment compares points allowed by position to league averages, using 65% season and 35% last five, six games of shrinkage and a 35% effect weight. K and DEF retain provider and market estimates. The optional current.parquet file supplements the historical database for completed weeks of the current season.

Scenario assumptions are heuristic. Unavailable or limited players transfer 60% of projected missing carries to RBs and 45% of targets to RBs, WRs and TEs in proportion to remaining projected opportunities. Each carry adds 0.43 and target 1.5 PPR. Inside-five carries get a separate TD component. A missing starting QB can reduce WR/TE production by 15%. Adjustments are clipped to minus six through plus ten. Capacity scales the mean and its square root scales score dispersion. Overrides cannot create a projection for someone absent from the projection pool. Historical injury tags were unavailable, so the matchup backtest isolates the projection changes without these injury scenarios.

### Running back workload updates

Current and Game events use a single Sleeper projection set for each backfield. When a team has fresh projected carries, its latest RB rows replace that team’s saved rows together, including new backs. A player omitted from the new split cannot also donate the old projected carries. A team without any fresh projected carries keeps the saved split. The server uses the last successful feed when a refresh fails. On a cold start without a feed, it uses the weekly snapshot.

If the set of backs projected for carries changes, the app shows the new split in player details, suppresses Optimized and omits the archived market contribution from Enhanced for those backs. Independent still uses prior NFL workload and injury history and can overestimate a returning player's teammate. Historical replays continue to use their archived input data.

## Waiver comparisons on Cloud Run

Open Waivers, choose a starter and model, search by player or team and select **Simulate & save**. The comparison holds the other starters fixed and uses the same simulated games for both lineups. The matchup change is the candidate's win probability minus the starter's in percentage points. The 80% range spans the 10th through 90th percentiles. Runs use live scoring and default injury assumptions independently of edits on the lineup tab.

Authenticated GET /waivers returns season, week, slots, unrostered candidates and the 30 latest saved comparisons this week. POST /waivers accepts application/json with season, week, slot (integer index), starter (current player ID), player (candidate ID) and engine (benchmark, independent, events or enhanced). Use IDs from GET. The server rechecks rosters, model coverage, positional eligibility and kickoff times. A successful POST returns result and history. Each run saves a new private weekly SQLite snapshot under the waivers prefix in TRACKER_BUCKET using the Cloud Run service identity. Concurrent saves retry against the newest version. This feature requires the configured cloud archive and live feeds.

Only players with projection and model coverage and a matching unstarted slot appear. Unrostered players may still have claim restrictions. Confirm availability in Sleeper. Sunday never submits claims, drops players or edits the roster.

## Game events and validation

The default is the original aggregate-score benchmark. Select Game events in Sunday to run the experimental engine on the same weekly roster and scoring snapshot. Tap a player for the simulated stat line, PPR contributions, one example game near the mean, historical accuracy, workload variation and threshold probabilities. In Lineup & injuries, compare two eligible players to see their chance of winning outright and tying across paired draws. These percentages differ from winning the fantasy matchup. Use Reset all to clear risk, team wind and player volume overrides.

After the initial CSV setup, run these commands in order before starting Sunday. Keep the play-by-play files and generated reports in SIM_DATA.

```sh
python opportunities.py
python evaluate.py
python sim.py
python sim.py --events
python -m unittest
```

opportunities.py downloads missing 2023–26 regular and postseason [nflverse play-by-play files](https://github.com/nflverse/nflverse-data/releases/tag/pbp). Only earlier regular-season games inform estimates. Use a fresh data directory to refresh a season. The offline app requires the cached play-by-play, player replay and reliability reports. sim.py --events writes teams_events.csv separately, leaving teams.csv as the default. The app only needs the default teams.csv.

### Assumptions behind the challenger

- Team pace and play mix use earlier games with four games of prior weight. Possessions share game pace. A simulated lead shifts pass rates. The team play count is two plays per drive plus a Poisson count, bounded to 30–95. Passing and rushing efficiency allowed are adjusted against opponents' own earlier efficiency, with eight games of prior weight.
- Weekly projected targets and carries blend with up to five recent appearances. A shared finite budget is split using normalized gamma weights and sequential binomial draws, with residual volume for untracked teammates. Routes are estimated from snaps and target demand. Missing carries and targets use the existing transfer parameters. The opportunity pool includes projected teammates, not an authoritative depth chart. The model cannot project a new starter with no data.
- Catch rates, yards, fumbles and touchdown rates use smoothed projections, prior air yards, red-zone targets and carries at or inside the five. The quarterback receives passing production from tracked and residual receivers. One primary passer and kicker per offense are modeled. Positive gamma yardage approximations omit negative plays. Interceptions, sacks, takeaways and points conceded inform D/ST. Kick distance bonuses and untracked offensive output are approximations. Two-point plays, individual return scoring, exceptional special teams events and every scoring interaction are not simulated. Official replay still uses all recorded league stat keys.
- Manual wind replaces the kickoff forecast wind and gusts. A user-entered RB carries or WR/TE target line receives 35% weight. Sportsbook props require manual entry. Events uses the benchmark's pregame manager ranking for opponent decisions. Managers cannot see simulated scores before choosing. The postseason variant shares a small workload shock across weeks.
- Player replay uses 1,500 draws per player-week and includes active games with at least four projected league points and a known team. Historical team links use box scores. Coverage includes 2024 and 2025 Weeks 1–17 and available 2026 records through Week 14. Some Week 14 records are missing in the local database. These games were not isolated from initial model development. Do not interpret them as a prospective trial. No historical injury tags were available to isolate injury redistribution accuracy.
- player_replay.csv contains matched observations. player_positions.csv, player_bands.csv, player_seasons.csv and player_reliability.csv summarize error. start_sit.csv evaluates within-week, same-slot pairs separated by at most five projected points, excluding actual ties and awarding half credit for predicted ties. Pairs overlap. thresholds.csv compares forecast and realized 10+, 15+ and 20+ rates. Raw interval hit rates and widths are shown separately. interval_check.csv evaluates position-specific interval corrections learned on 2024–25 against 2026. The extra position-adjusted UI range uses all earlier active performances and a finite-sample 80th percentile of interval misses. The table keeps raw ranges. Neither coverage nor a close matchup result is guaranteed.

## Week 16 context update

Run `python feeds.py` for a first snapshot. Reloading Sunday requests refreshed public Sleeper injury, practice and depth fields and NWS forecasts after 15 minutes per running instance. A failed request retains prior data. Check timestamps before lineup lock. Base rosters, schedule, market and Sleeper projections stay fixed. The pre-injury Seattle projection pool preserves Charbonnet's opportunity budget. Players without projected touches create no additional budget, including Barkley and Shipley in this snapshot. Never combine two projection snapshots. No lineup changes are submitted.

- An RB with at least eight projected carries qualifies for reduced history if first on the depth chart or projected at least four carries above recent usage, and an unavailable RB averaged at least four carries plus targets in his last five appearances. History weight falls to 10% of normal and market weight halves. Event carry demand also accounts for expected game script. Manual availability overrides change transferred workload while the role classification follows the feed.
- Reallocate 65% of missing inside-five demand separately. Estimate demand using projected carries times a recent inside-five rate with one success in 25 prior carries. Use 32% conversion and subtract the expected inside-five TDs from projected rushing TDs before simulating longer TD runs. Goal attempts are a subset of carries. The benchmark uses expected added TD points. These are configurable assumptions.
- RB defense combines 45% position scoring effect and 55% component projection error. Compare matched rushing and receiving production to projected totals in prior games, shrink toward zero with ten prior games and cap at 30% either way. Blend by projected rushing contribution. Game events blend that result equally with each component before applying defense weight. Matched player samples may exclude missing projections and differ from total points allowed.
- Questionable availability uses the body part priors in config, minus 15 percentage points for DNP or plus 10 for full practice when reported. Other tags retain their configured defaults. These are assumptions. No medical inference or independent clearance verification.
- Nine outdoor home venues are mapped for this slate. Unmapped and covered stadiums default to neutral. Effective wind includes 30% of gust excess. Each mph above 12 adds 0.7 percentage points of penalty, precipitation probability adds up to 2.5 points, and each degree Fahrenheit outside 32–90 adds 0.1 point. Cap at 23%. Benchmark sensitivities are 1 for passers and receivers, 1.3 for kickers, −0.15 for backs and −0.25 for defenses. Game events shift pass rate, completions, yardage and kicks. The feed measures precipitation chance, not rainfall intensity.
- Historical injury and forecast snapshots were unavailable. Earlier reliability tables remain labeled separately. Neither the new role thresholds nor weather effects have been prospectively validated.

## Private Cloud Run

With the virtual environment active, set SIM_DATA and CLOUD_PROJECT externally. CLOUD_REGION defaults to us-east1. Use a billing-enabled project with Cloud Run, Artifact Registry and Cloud Build available. Run `./deploy.sh` to stage an allowlisted private snapshot under SIM_DATA, deploy with IAM and the preconfigured Identity-Aware Proxy, check that anonymous data access is denied and verify the Google login redirect. The service scales from zero to one instance and handles one request at a time. Build artifacts and private source bundles may incur storage costs. Do not publish the image or its snapshot. For the authenticated smoke test, open the service URL with the allowed Google account and verify the count after each engine finishes. The original verify_cloud.py uses an IAM token for deployments without IAP.

## Independent model and comparison view

Activate the project environment, point NFL_DB to the local DuckDB and SIM_DATA to the weekly data directory. Run `python train_sunday.py` after updating the data. This is also the last step of `python data.py`. The app requires independent.json from the same week. Stage only the derived model, keeping the original DuckDB and research exports off Cloud Run. The independent forecast can be built via train_sunday.build() without projection files. The comparison and existing engines still require provider forecasts.

* Inputs include local player_game rows from 2023 onward, the current-season NFL parquet supplement, weekly actual stats for snaps, team defense and league scoring, ID mappings, the schedule, home field and implied team totals. Games are restricted to regular-season weeks 1–17 before the target. Historical rosters are used for evaluation only. Base predictions condition on playing.
* Before each week, standardize prior features and refit one ridge model per position with a penalty of 90. Predict PPR and related volumes jointly. Use recent five, two and one-game means with prior-season carryover, plus team and opposing yards per carry, sacks, pressure, play mix and recent position scoring. Front metrics use six games plus four prior games. The weekly correction is the last 300 position residuals divided by their count plus 120. New players with no history enter with zeros and cold-start flags.
* Sample correlated empirical errors by position and five-point forecast band, pooling to the position below 75 observations. A shared game, offense, touch and player shock drives ranks, then 501 empirical quantiles convert ranks to PPR error. Truncate at minus two PPR or minus four for defense. Historical active-game errors include early exits. The Independent engine does not separately apply the other engines' injury hazard. Play probability and capacity overrides still apply.
* A replacement case means the prior three-game RB workload leader had at least nine carries plus targets per team game, had no recorded row the following game and a remaining back with at least one prior opportunity took the highest remaining workload rank. Missing rows may reflect causes other than injury. Estimate the lift over the prior forecast after clipping PPR residuals to −12 through 24 and carry residuals to −10 through 22, with ten neutral cases. At runtime scale by missing workload relative to the sample mean, capped at 1.5. The independent model only applies this transfer to the highest-priority available backup. Missing recent high-snap linemen with a doubtful, out or IR tag reduce the skill projection by 2% each, capped at 8%. These adjustments are provisional.
* Public Sleeper Picks pregame lines for yards, receptions, carries and binary TD prices are separate from fantasy projections. Only standard paired over/under lines for this week are admitted. The optional Independent blend uses 25% of differences in yardage and reception components, capped at 6 PPR before weighting. Carries substitute when rush yards are absent. Anytime TD prices are displayed as normalized implied probabilities only. They are not estimates of total touchdowns. Manual volume overrides take priority. Market lines approximate typical outcomes and may differ from means.
* The visible page refreshes scores every minute. Pulse uses ESPN game state, clock and last play with Sleeper actuals scored in full PPR. Pregame columns remain available. The selected engine adds accrued points to the expected remaining time fraction of the mean and scales the residual by its square root. Final scores replace simulation draws. No play-specific win model, in-game injury diagnosis or score correction guarantee. The clock and box score can lag separately. Switch Live scoring off to compare hypothetical lineups. The server rechecks a configured league on page reload after a minute and falls back to the roster snapshot if the new roster cannot be modeled. Changes never write to Sleeper.
* See independent-walk.csv for pregame predictions and independent-backtest.csv for the matched evaluation. The automatic weekly training pipeline refits coefficients, bias and error curves. The cloud trainer advances the playoff round using the posted matchup within the configured season. Use fresh weekly inputs and preserve the pregame archives.

## Accuracy tab and pregame log

Cloud Scheduler starts the private Sunday tracker job every ten minutes during the configured season hours (Eastern). A new week starts with a backup capture. The job normally refreshes hourly and samples every ten minutes during the last 75 minutes before scheduled kickoffs. Cloud Run need not have an open browser. Each deployment pins the job to the same image as the web app. New weekly inputs come from the private Cloud Run trainer. Pause the scheduler after the final correction window.

The job checks ESPN game status and kickoff again after computing 100,000 seeded draws. Only scheduled games with a strictly future kickoff can receive a forecast. The latest successful pregame record wins. The tracker covers the two matched rosters, including bench and reserve, without what-if pickups or manual settings. Sleeper uses refreshed stat projections scored under the configured PPR rules. Current keeps the deployed weekly baseline so injury transfers are applied once. Independent uses the local model with optional prop blending off. The app can differ between refreshes. Feed delays, missing players and roster changes can cause older or incomplete snapshots. Check the timestamp in Accuracy.

The tracker stores every version as a new private object. Final games use Sleeper stats and the week's stored scoring rules, with corrections checked for seven days after the last tracked kickoff. Missing participation stays unscored. A confirmed appearance with zero points counts. Averages include only matched rows with all forecasts and final scores. Ties count for each closest model. All weeks weights each player-game equally.

Provision a private uniform-access bucket with public access prevention. Set TRACKER_BUCKET or use the project name suffixed with -forecast-log. Grant the runtime object creator and viewer on that bucket only. Enable Cloud Scheduler and create the sunday-clock service account in the same project. Set SLEEPER_LEAGUE_ID, CLOUD_PROJECT, SIM_DATA and optionally CLOUD_REGION before running deploy.sh. The script configures job invocation and runs an initial capture. Keep the archive dedicated to one league. The web endpoint /accuracy is read-only behind Google sign-in. The local development server does not read production history. Scheduler, job executions and storage can incur cloud usage charges.

## Cloud training and weekly releases

Sunday uses a Cloud Run job named sunday-trainer. Cloud Scheduler starts it at noon and 6 pm Eastern on Wednesdays and Thursdays in the configured football months. The first successful run creates a release. Later attempts skip an already released championship. These are recurring schedules, so pause the jobs after the season and the seven-day scoring correction period if they will no longer be used. Scheduled jobs, builds, storage and data transfer can incur Google Cloud charges.

The currently deployed seed targets the 2026 playoff transition from Week 16 through Week 17. A new season requires a reviewed season configuration, league identifier, roster and schedule, a new seed and a deployment. The weekly job does not change a lineup or require the local database. The standalone local app remains on its local inputs.

### One-time setup for a fresh deployment

1. Configure the private app and tracker as above. Create a separate bucket with public access prevention and uniform access. Set MODEL_BUCKET or use the project name suffixed with -sunday-models. Grant the runtime storage.objectViewer and the sunday-trainer service account storage.objectCreator and storage.objectViewer on this bucket only.
2. With NFL_DB and SIM_DATA set, run python seed.py once. Copy training-seed.zip to seed/YYYY-WW.zip in the model bucket, replacing YYYY and WW with the configured season and base week. Do not overwrite previous seeds. The archive contains the historical player-game features and sets of rostered player IDs by week. It excludes account fields and individual fantasy team assignments.
3. Run ./deploy.sh with the configured project, region and league. It deploys the same image digest for the service, tracker and trainer, and grants the scheduler account invocation on the two jobs. For a non-promoting check, execute the training job with the execution-only override VERIFY_ONLY=1. This tests the base week and writes only to checks/. Never persist that override on the scheduled job.

### Promotion checks

The trainer requires the previous NFL slate to be final and the upcoming slate to be scheduled. It refreshes NFL player stats, play-by-play and schedules from nflverse, plus Sleeper's bracket, rosters, player directory, scores and projections. It retains historical ID mappings, the weekly benchmark baseline, and the earlier historical calibration tables. The existing weather and injury feeds remain active. Weather availability is best effort.

The trainer verifies full-PPR scoring, previous team totals, NFL team coverage, current roster availability, historical replay coverage and finite 100,000-draw output for all three simulation engines. The independent model uses prior-week data. Backtest metrics are historical comparisons and do not replace live accuracy scores. Only after a second kickoff check can a job create weekly/YYYY-WW.zip. Conditional object creation prevents replacing a published week. A failed run leaves the previous release active. Inspect Cloud Run job logs for the failing check and retry before kickoff. The job never backfills predictions after kickoff.

The private web server checks for a newer package at startup and at most once every five minutes while serving requests. The tracker checks before each execution. Both load the same data-only release and the web footer reports its training time. The Accuracy tab continues to read the separate, append-only pregame log. Model rollout tests use isolated synthetic week data and must never write to the weekly prefix.

## Typical and component accuracy

Typical estimates a median full-PPR score for projected RB, WR and TE players with at least four projected PPR points, conditional on playing. The point estimate is separate from the simulated mean, lineup odds and injury overrides. The app uses current projections where available and the weekly snapshot as a fallback. It freezes pregame predictions and individual stats through the existing tracker. After a confirmed final appearance, Accuracy → Typical displays projected minus actual targets, catches, receiving yards, receiving touchdowns, rushing yards and rushing touchdowns. Older games without a recorded estimate stay blank.

- Target competition uses the full projected offense, with a team budget bounded by projected pass attempts, five previous team appearances and 160 targets of prior weight. The live range uses 100,000 seeded joint target allocations at projected team volume. The backtest uses their analytical expectations.
- Receiving touchdowns use prior play-by-play. End-zone targets are inferred when air distance reaches the goal line. Other opportunities are grouped into red-zone plays, explosive catches of at least 20 yards and remaining targets. Conversion rates pool previous-season evidence by position. Individual usage includes the previous season at half weight, earlier weeks this season and a 40-target prior.
- Each position and stat has its own nonnegative weights summing to one. Inputs include Sleeper, recent NFL performance and competition-adjusted receiving estimates where applicable. Expected stats are scored under league rules, retaining other Sleeper scoring categories. A position-specific adjustment based on past median residuals estimates Typical. The expected stats precede that adjustment.
- Run `python component_replay.py` with SIM_DATA pointing to the existing replay inputs. It needs weekly NFL rosters, play-by-play, the compact game seed or NFL_DB, player mapping files, weekly Sleeper projections and stats, enhanced season replays and prop-comparison.csv. It writes component-replay.csv, component-validation.json and component-fit.json outside the checkout. Only a passing fit for the configured season is enabled. The historical fit stays fixed through the season. Weekly cloud releases refresh player histories and team context.

### Validation through 2026 Week 14

The 2025 replay trains on 2024. The 2026 replay trains on 2024–25. Rows cover matched league players who played and had projected PPR of at least four. Results exclude unavailable games and omit player-weeks without common baseline coverage. This retrospective replay uses historical weekly rosters and archived projections, whose exact pregame collection times are not universally verified. Optimized includes some untimed closing lines and falls back to Current when no usable quote exists. Current uses the 100,000-draw replay. Enhanced and Game events use their existing historical replays.

| Absolute error in PPR | 2025 (1,327) | 2026 (1,308) | Pooled (2,635) |
| --- | ---: | ---: | ---: |
| Typical | 5.990 | 5.979 | 5.984 |
| Optimized | 6.052 | 6.003 | 6.028 |
| Game events | 6.100 | 6.064 | 6.082 |
| Current | 6.125 | 6.072 | 6.099 |
| Enhanced | 6.138 | 6.066 | 6.103 |
| Sleeper | 6.143 | 6.063 | 6.103 |
| Independent | 6.242 | 6.276 | 6.259 |
| Component mean before median adjustment | 6.146 | 6.060 | 6.103 |
| Adjusted Sleeper | 5.992 | 5.963 | 5.978 |

Deployment requires lower mean absolute error than Current and Sleeper on the 2026 holdout and both test seasons pooled. Paired resampling of 31 season-weeks (10,000 draws) gave a pooled 95% improvement interval of 0.97–2.78% against Current, 1.07–2.83% against Sleeper and −0.36–1.79% against Optimized. Typical slightly increased RMSE relative to Current (7.759 vs 7.720). Adjusted Sleeper did slightly better overall. These results support a separate median estimate for absolute error. They do not establish that component modeling alone improves PPR prediction or that the median should replace expected scores in matchup simulations.


## Adjusted Sleeper

Adjusted Sleeper is a separate estimate of median PPR for active RB, WR and TE players projected at 4+ PPR. It adds the historical median of actual minus Sleeper to the unrounded league projection. Position estimates are pulled toward the pooled median using 100 additional observations of weight. The floor is zero. It does not alter scenario simulations. The green number below Sleeper shows the adjusted forecast. Select Adjusted Sleeper in Accuracy to review signed errors and weekly MAE on the private app.

Run `python component_replay.py` to generate sleeper-median.json alongside the other replay artifacts. The fit uses only prior seasons, with 2024 for the 2025 replay and 2024–25 for 2026. The 2026 corrections are −1.40 RB, −1.63 WR and −1.08 TE. These coefficients stay fixed for the season. The app refreshes the underlying projections, and the scheduled tracker freezes the latest eligible reading before each kickoff. Games without a saved reading are left blank.

The deployment check requires lower unrounded MAE than all seven existing forecasts on both the 2026 sample and pooled sample. The full comparison, week wins and 95% paired week-bootstrap intervals are in the adjusted and week_wins sections of component-validation.json. The model was previously examined on these weeks, so this is a repeated retrospective comparison. It is not a fresh prospective test.

Across 31 matched weeks, Adjusted Sleeper beat Sleeper in 26 weeks and Typical in 16. Pooled relative MAE improvement versus raw Sleeper was 2.05% (95% interval 1.21% to 2.84%). The 0.11% improvement versus Typical was inconclusive (−0.18% to 0.41%). Pooled RMSE was 7.738 versus 7.695 for Sleeper. Typical edged it in 2025, and Optimized had the lowest pooled RB MAE. Use weekly tracking to evaluate future performance.

## Typical V2 experiment

Install requirements-v2.txt in a research environment. Set SIM_DATA to the replay directory. After generating component-replay.csv and preparing the Enhanced historical inputs, run `python typical_v2.py`. Use `--reuse-inputs` only with the same data snapshot. Optional `--preview` gets current Sleeper projections and filters the local preview to unstarted games using the NFL schedule. Preview assumes participation and does not write to Sleeper or the pregame log.

The model fits CatBoost MultiQuantile to the difference between PPR and the projected Sleeper line, divided by the square root of the line plus four. Weights reverse this scaling in the loss. It learns interactions between projected usage, prior team target share, snaps, experience, positional competition, end-zone opportunities, prior misses, opponent performance, rest, team lines, injuries and available pregame props. Same-week game outcomes are excluded. Forecasts use the 20th, 50th and 80th percentiles, sorted to prevent crossing. These are conditional estimates, not minima or maxima.

The 2025 development replay selected 25 trees of depth three from six configurations trained on 2024, using average quantile loss. Models trained on 2024–25 then predicted 2026 Weeks 1–14. The 2026 sample had been used for earlier model comparisons. Only V2 settings were held out. The two-season pooled result includes development data. Archives lack uniform as-of timestamps for league projections and team lines. Player props are filtered to dates before kickoff. Verified current-week injury signals were unavailable in the 2025 and 2026 evaluation inputs. Prior venue conditions proxy weather because a forecast archive was unavailable. Live context can differ from the replay.

The comparison uses the same active, matched RB/WR/TE sample as Typical. Start/sit counts compare submitted starters to eligible bench players for their specific slot, excluding tied outcomes. Multiple comparisons can share a player. Lineup gains optimize eligible slots jointly, holding all unmatched starters fixed. These retrospective comparisons assume availability, ignore staggered lineup locks and cannot establish how many matchups would have been won.

Outputs under SIM_DATA include v2-comparison.csv, v2-report.json (interval coverage, paired week bootstrap and selection scores), v2-replay.csv and optionally v2-preview.csv. On 1,308 2026 cases V2 MAE was 5.957 vs 5.963 for Adjusted Sleeper. RMSE was 7.746 vs 7.744, with 869 vs 870 correct eligible comparisons out of 1,296. The 20–80 interval covered 56.7% against a target of 60%. Pooled V2 MAE was 5.9875 vs 5.9777. V2 is experimental in both apps. It does not change simulation results, scenario inputs or lineup rankings.

Run `python typical_v2.py --preview` and then `python export_v2.py` before staging the season image. Export checks numerical parity with CatBoost and writes v2-fit.json and v2-history.csv in SIM_DATA. Cloud Run uses NumPy for inference. The annual fit and years of experience stay fixed for this season. Each week the service adds newly completed games using the active player directory, reads refreshed weekly Enhanced features and recalculates workload from current Sleeper projections. A team change can misattribute the prior week's opponent. The weekly release checks that V2 produces forecasts. For RB, WR and TE, missing weekly context or a projection below four PPR leaves V2 blank.

The green V2 figure under Forecast is the median. Expand the row to see the central 60% range. The scheduled tracker saves the last pregame estimates for both rosters, excluding extras. In the private accuracy view select Typical V2 to review absolute error and range coverage on confirmed appearances. Score corrections update these metrics. Earlier kickoffs are never backfilled. Guest access excludes the archive.

### V2 for quarterbacks, kickers and defenses

Run `python export_positions.py` alongside the skill-position export before `python stage.py`. It reads weekly Sleeper projections and final stats, the roster and schedule archives, and player_replay.csv in SIM_DATA. The container needs v2-positions.json. The replay CSVs and v2-positions-report.json stay local. A separate CatBoost quantile model for each position uses the league scoring rules and estimates conditional PPR if the player appears. The cloud refreshes inputs weekly and preserves the season fit. The same pregame tracker stores all three quantiles and scores the median and interval after final results. The forecast engine and lineup decisions are unchanged.

- QB uses passing, sacks, interceptions and rushing projections. K uses field goal attempts, distance, makes and extra points. Both require at least four projected PPR.
- DEF uses sacks, takeaways, yards and points allowed. It requires a projected points-allowed value and a baseline above −4, the scoring floor. Negative outcomes are allowed.
- Common inputs include home field, rest, implied totals, six previous appearances within the season and six prior opponent weeks with shrinkage. Weekly outcomes are shifted before computing predictors. Historical team assignment uses weekly roster IDs, with unique name and position matching for missing IDs. Later weeks in the deployment use the export directory to associate newly completed games, which may miss roster changes.

The 2025 development replay selected tree depth and count by average quantile loss using 2024 training data. Refitting on both prior seasons gave the following 2026 Weeks 1–15 results for projected players with confirmed appearances. Historical line and projection timestamps are incomplete, so these are replay estimates. Lower mean absolute error (MAE) is better. Coverage measures the share inside the central 60% interval.

| Position | Games | V2 MAE | Sleeper MAE | Coverage |
|---|---:|---:|---:|---:|
| QB | 445 | 6.105 | 6.102 | 59.1% |
| K | 444 | 4.093 | 4.047 | 59.7% |
| DEF | 448 | 4.146 | 4.181 | 64.1% |

The 95% paired weekly bootstrap intervals for the MAE difference include zero at QB and DEF. Sleeper had lower kicker error. All three V2 models remain experimental. The report also compares the subset shared with Current and Game Events.

### Offline RB workload experiment

Install `requirements-rb-lab.txt` in the research environment and run `python rb_workload_lab.py` after the V2 replay. The script reads weekly rosters and Sleeper stats and projections. It writes rb-workload CSVs under SIM_DATA for the same matched RBs as the V2 league comparison. Labels for snaps and carries are excluded from predictors. Historical usage resets each season. Four-week forward blocks seed the first training year after four weeks of history. Later years use prior seasons for model fitting. The two-stage model adds predicted snaps, snap change and carries to the RB CatBoost inputs. Role changes are defined as an absolute difference of at least four between projected carries and the prior five-game average. The experiment has no verified archive of pregame starter announcements and does not affect the app.

## Experimental V3 workload ensemble

V3 supplies workload features behind the scenes. Expand a player for estimated snaps, carries and targets where available. The scenario simulator still drives the Start or sit table. An amber badge means the highest and lowest available projections differ by at least five PPR. The comparison includes Sleeper, Adjusted Sleeper, Current, Independent, Optimized, Typical, V2 and V3 where available. Changing simulation inputs can change the spread. This is a review prompt, not a recommendation to start the higher estimate.

For paired prospective results, choose V3 on the private Accuracy tab. Weekly pregame captures store ranges, workload estimates and flags. The tracker locks games at kickoff, scores final appearances only and updates for stat corrections. The forecast log remains private. Missing final snap counts stay unavailable. In-flight and earlier games receive no backfilled V3 score.

### Reproduce the analysis

Use a dedicated Python 3.12 research environment with requirements-v3.txt and an OpenMP runtime. Point SIM_DATA at the existing replay assets, including V2 exports, earlier model replays, weekly rosters, projections and stats, schedules, player ID links, play-by-play, player-game history, injury reports and any licensed market inputs. Run these in order.

1. `python v3_frame.py` writes the full projected slate and a separate outcome table.
2. `python train_v3.py` computes prior usage and situation features, trains each position and exports v3-fit.json, v3-selection.json and v3-holdout.csv. Tree predictions must match native inference before export. No serialized Python objects are loaded in production.
3. `python validate_v3.py` writes v3-matched.csv and v3-report.json, including paired mean absolute errors, weekly bootstrap intervals, roster metrics, start/sit counts, alert subsets and workload errors.
4. Run `python -m unittest`. Stage and deploy only with all model artifacts present. Cloud Run refreshes weekly inputs and verifies coverage. The position ensembles, trees and simulation residuals are fixed through the season. Run the research pipeline again for a new season.

### Assumptions and limitations

- The training pool contains projected active players with at least four PPR and team defenses with valid points-allowed projections above the scoring floor. Workload histories use only earlier games, including low-projection teammates. Injury tags without a usable pregame time are excluded from same-week historical features. The live slate removes confirmed unavailable teammates. Prior starts and current depth order are distinct signals. There is no complete, timestamped pregame starter-announcement archive.
- Features include prior 1/3/5 appearances, offensive snaps, start frequency, time since playing, red-zone and inside-five work, touch rates, vacated opportunities, coach rotation, team and opponent performance, betting lines and available player props. Third downs, two-minute situations and trailing scripts measure opportunities. Historical target share per dropback approximates receiving involvement. It cannot establish true route participation. Some archive snapshots lack exact forecast times. Live outdoor weather adjustments and late injury updates are not validated by this replay. Historical weather uses earlier venue conditions.
- Ridge regressions jointly estimate workload, a clipped linear probability for at least one rushing or receiving TD, and efficiency with low-volume yardage estimates shrunk toward historical rates. QB passing touchdowns are excluded from that TD probability. Preseason fits use earlier seasons. The first training season uses expanding four-week blocks after four initial weeks. The PPR layer learns residuals from Sleeper using these forward estimates. RB, WR, TE and QB stacks retain a 10% workload regression contribution.
- Each position tested 19 base candidates and 1,504 total weight combinations including regularized stacks, tree ensembles, quantile regression, Bayesian ridge, position and volume corrections and raw Sleeper. Selection used 2025 mean absolute error, with 2024 training. Refit used 2024 and 2025. The 2026 season evaluated the selected weights. Previous model research used this season, so prospective evaluation is important.
- Each forecast uses 100,000 seeded draws from 2025 full-game errors for that position and projected score tier, recentered on the learned median. They estimate the 20th and 80th percentiles. These are approximate intervals. The simulator samples score residuals and does not replay every individual snap. The probability model and score estimates assume participation.

### Player projections

The board shows Sleeper, the V5 full-PPR median and its 20th–80th percentile range, and the experimental V4 probability of outscoring a named alternative. A starter faces the highest-ranked eligible rostered backup. A bench player faces the lowest-ranked starter they can replace. Tap the probability to open that comparison without changing the lineup. Opponents, locked games and unsupported positions have no V4 pick. Manual scenario settings suspend these comparisons.

After kickoff, the private board compares saved V5 forecasts when available, falling back to saved V2 forecasts, with actual PPR. Expand the row for other saved forecasts. Earlier models remain accessible through Accuracy, historical research and advanced simulation settings.

### V4 start/sit experiment

Use **Lineup & injuries → Head to head** with default settings and two eligible pregame RB, WR or TE alternatives. The first V4 percentage estimates which active player will score more full-PPR points, excluding ties. It uses a logistic pair model anchored to V2 with workload, scoring disagreement and teammate features. Its internal ranking is never presented as fantasy points.

Team win chances answer a separate question. Only the selected slot changes. Each candidate gets a V2-centered distribution based on historical errors at that position and projection tier. For RBs the simulator first draws one of five shares of team RB carries. Open an RB row for the five probabilities conditional on playing. Individual shares are marginal probabilities and do not enforce a joint allocation across teammates. The draws retain the selected simulator's ordering, availability and workload scaling. All other starters and the opponent use that simulator. Small differences can be noise.

Private Accuracy counts comparable pregame starter/bench decisions. Both players must have forecasts in the same capture. The pair locks at the earlier kickoff. Only non-tied final scores with confirmed appearances count. Later projections for the second player cannot revise the locked comparison. Changes to a submitted lineup after the first kickoff can make the saved scenario hypothetical. This review tracks the direct picks against V2. It does not score matchup counterfactuals.

After the V3 replay, run `python hybrid_lab.py` then `python validate_v4.py` in the research environment. The latter trains the pair model on earlier seasons, exports v4-fit.json and writes v4-report.json under SIM_DATA. Cloud inference uses frozen weights, refreshed weekly inputs and the scheduled pregame tracker. Refit before rolling the season forward.


### Reproduce V5

With the V3 research requirements and private artifacts, complete the V4 and hybrid studies in order. Run `python hybrid_final.py`, `python hybrid_review.py`, `python validate_v5.py` and `python export_v5.py`. This writes the private v5-report.json comparison and v5-fit.json residual pools. The deployment bundle requires the V2, V3, V4 and V5 artifacts. Use `python -m unittest test_v5` for the isolated V5 tests.

V5 uses a position-specific combination of V2, V3 and Sleeper. The sport-specific component weights, discounts, script terms and caps are fixed in v5.py. They are informed by exploratory results. The model uses V3 opportunity shares on third downs, in two-minute situations and near the goal line. These are play-by-play proxies for personnel usage. Pregame team projections and absences affect opportunity estimates. An announced starting assignment alone carries no guarantee of workload.

A dated market snapshot supplies comparable passing, rushing and receiving yards and catches. Free source coverage varies. The cloud refresh checks the latest commit to the public prop feed described in PROPS.md, matching names uniquely within scheduled matchups. Quote changes require distinct timestamps. Commit time approximates availability. If an update fails, existing dated observations remain available. Missing markets contribute zero adjustment. A detected RB split change suppresses the direct market correction. Historical raw data and private model weights are excluded from Git.

Conditional ranges resample prior-season V2 errors by position and scoring tier, recenter at V5 and widen for sparse or changing workloads. Each simulated quarter changes the lead and therefore later pass/run opportunities. The score paths approximate game scripts. The median is computed directly. The simulated 20th and 80th percentiles use 100,000 seeded draws. Weekly cloud refresh updates the inputs. The positional formula and prior-season pools remain fixed until a new research release.
