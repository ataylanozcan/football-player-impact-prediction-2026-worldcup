# Master Thesis Code Package: Online Data Version

This model is designed to run by fetching several online sources and without manually prepared CSV files. The default command downloads all required input data from online sources, creates model features, trains the prediction models, simulates the 2026 FIFA World Cup, and writes outputs for thesis.

## Main command

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --simulations 1000
```

The pipeline downloads these inputs automatically:

1. `data/raw/matches.csv` from `martj42/international_results`.
2. `data/config/worldcup_2026_groups.csv` from the official FIFA 2026 standings page.
3. `data/config/worldcup_2026_r32_slots.csv` from the official FIFA 2026 bracket page content.
4. `data/config/worldcup_2026_knockout_edges.csv` from the official FIFA 2026 bracket page content.
5. `data/raw/player_stats.csv` from online player-statistics sources:
   - StatsBomb Open Data creates historical 2022 World Cup player snapshots.
   - Kaggle current-season football player statistics creates the current player snapshot.
6. `data/raw/team_aliases.csv` is generated automatically from downloaded team codes and aliases.

No manual input file is required in the normal workflow.

## Outputs

After a successful run, use these files in the thesis:

```text
data/processed/player_pis.csv
data/processed/team_snapshot_features.csv
data/processed/team_features_current.csv
data/processed/match_features.csv
models/ensemble_model.pkl
output/model_metrics.json
output/test_predictions.csv
output/worldcup_2026_champion_probabilities_baseline.csv
output/worldcup_2026_simulation_baseline.json
output/confusion_matrix.png
output/model_comparison.png
output/win_probabilities.png
output/shap_feature_importance.csv
output/shap_feature_importance.png
```

## Source log

Every online download is recorded in:

```text
data/raw/source_log.csv
```

Use this file to document the data provenance in the thesis.

## Important options

Use Kaggle as a required source:

```bash
python run_pipeline.py --require-kaggle --simulations 1000
```

Skip StatsBomb historical snapshots:

```bash
python run_pipeline.py --skip-statsbomb --simulations 1000
```

Skip Kaggle and use only StatsBomb snapshots:

```bash
python run_pipeline.py --skip-kaggle --simulations 1000
```

This last option is useful for testing, but it is weaker for 2026 prediction because StatsBomb World Cup 2022 is not current 2026 club-form data.

## Kaggle note

The default Kaggle dataset is:

```text
hubertsidorowicz/football-players-stats-2025-2026
```

Some Kaggle environments may require authentication or acceptance of dataset terms. This is not a manual data file. It is normal online access control from Kaggle.

## Academic note

The code records provenance automatically, but final thesis results should still state the access date, source URL, and relevant licence or terms for each dataset. Do not insert final model accuracy or winner probabilities into the thesis until the pipeline has completed successfully and the values are taken from the generated output files.
