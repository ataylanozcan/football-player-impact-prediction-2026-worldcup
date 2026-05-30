# Algorithm to include in the thesis

## Aim

The algorithm predicts international football match outcomes and estimates 2026 World Cup champion probabilities using open-source historical results and player statistics.

## Inputs

The model uses:

1. historical international match results;
2. player statistics from club/league level;
3. national-team player statistics;
4. optional FIFA ranking data;
5. the 2026 World Cup group and Round-of-32 structure.

## Player Impact Score

For each player, counting statistics are converted to per-90 metrics:

```text
metric_p90 = metric / minutes * 90
```

Every metric is capped at the 95th percentile and normalized to a 0-10 range:

```text
metric_norm = 10 * min(metric, q95(metric)) / q95(metric)
```

The Player Impact Score is:

```text
PIS(player) = clip(league_strength * reliability * sum(weight_position,metric * metric_norm), 0, 10)
```

The position-specific weights are different for goalkeepers, defenders, midfielders, and forwards. Offensive, creative, defensive, possession, market-value, national-team, and availability variables are included.

## Team features

For every team and snapshot date, players are ranked by PIS. The pipeline creates team-level features such as average starting-XI PIS, median squad PIS, top-five PIS, squad value, pass accuracy, pressing intensity, interceptions, key passes, goals per 90, and national-team experience.

For a match, most features are relative differences:

```text
diff_avg_pis = home_avg_pis - away_avg_pis
```

## ELO and form

Pre-match ELO is calculated chronologically. Teams start at 1500. The home expected score is:

```text
E_home = 1 / (1 + 10 ^ ((R_away - (R_home + home_advantage)) / 400))
```

After the match:

```text
R_new = R_old + K * margin_factor * (actual_result - expected_result)
```

Rolling form features are calculated from previous matches only, using a five-match window.

## Target variable

The target is created from the real score:

```text
0 = away win
1 = draw
2 = home win
```

No random target labels are used.

## Model training

The pipeline trains:

1. majority-class baseline;
2. logistic regression;
3. random forest;
4. XGBoost, or a histogram gradient boosting fallback;
5. soft-voting ensemble.

The train/test split is chronological by default. Metrics include accuracy, balanced accuracy, macro F1, log loss, Brier score, confusion matrix, and classification report.

## Tournament simulation

The simulator uses the model's predicted probabilities for every match:

```text
P(away win), P(draw), P(home win) = model(match_features)
```

The group stage is ranked by points, goal difference, goals scored, and a deterministic strength fallback. The top two teams from each group plus the eight best third-place teams enter the Round of 32. Knockout draw probability is split between teams as an extra-time/penalty assumption.

Champion probability is estimated by Monte Carlo simulation:

```text
P(champion = team) = champion_count(team) / number_of_simulations
```

## Important limitation

If `player_stats.csv` contains only a current 2026 snapshot, that PIS data is used for tournament simulation but not back-filled into old training matches. To train the model directly on PIS effects, provide historical player snapshots with correct `snapshot_date` values.
