# Reference audit notes

Validation date: 30 May 2026.

The bibliography used in the thesis was checked against DOI records, publisher pages, official FIFA pages, GitHub repositories and dataset pages where applicable.

## Main corrections made

- Football prediction references were kept only when the publication details could be verified.
- The World Cup format and bracket are tied to official FIFA pages rather than secondary summaries.
- The historical-results source is tied to the `martj42/international_results` repository and is cited in the reference list.
- The current player-statistics source is tied to the Kaggle football players stats 2025-2026 dataset and is cited in the reference list.
- StatsBomb Open Data is described as an online optional event source with limited competition coverage and attribution requirements.
- The thesis no longer treats player statistics as a manually prepared source file in the normal workflow. The generated `player_stats.csv` is still validated because online datasets can change.

## Output consistency check

The thesis and code now use these output names consistently:

- `data/raw/source_log.csv`
- `data/processed/player_pis.csv`
- `data/processed/team_features_current.csv`
- `data/processed/match_features.csv`
- `output/model_metrics.json`
- `output/test_predictions.csv`
- `output/shap_feature_importance.csv`
- `output/shap_status.json`
- `output/worldcup_2026_champion_probabilities_baseline.csv`
- `output/worldcup_2026_simulation_baseline.json`
