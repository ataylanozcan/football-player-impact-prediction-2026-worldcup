# Online Data Guide

The project now uses online data by default. The normal command is:

```bash
python run_pipeline.py --simulations 1000
```

The collection step downloads:

- historical men's international match results from GitHub;
- official 2026 World Cup group and knockout configuration from FIFA;
- current player statistics from Kaggle;
- historical event-based player snapshots from StatsBomb Open Data;
- team aliases generated from the downloaded official codes.

The code does not require manually created `matches.csv`, `player_stats.csv`, group files, or alias files.

## What happens if a source fails?

- If historical match results fail, the pipeline stops.
- If FIFA group or bracket parsing fails, the pipeline stops.
- If StatsBomb fails but Kaggle succeeds, the pipeline continues.
- If Kaggle fails but StatsBomb succeeds, the pipeline continues, but the 2026 current-player component will be weaker.
- If both player-statistics sources fail, the pipeline stops.

## Source tracking

The file below records the online provenance:

```text
data/raw/source_log.csv
```

It should be used when writing the data-source subsection of the thesis.
