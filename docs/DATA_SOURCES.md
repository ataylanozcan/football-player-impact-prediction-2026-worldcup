# Online Data Sources Used by the Code

## Historical match results

The file `data/raw/matches.csv` is downloaded from:

```text
https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

The repository states that it contains men's full international results and provides a CC0-1.0 licence.

## World Cup 2026 tournament structure

The files below are parsed from the official FIFA standings and bracket page:

```text
data/config/worldcup_2026_groups.csv
data/config/worldcup_2026_r32_slots.csv
data/config/worldcup_2026_knockout_edges.csv
```

Source:

```text
https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/standings
```

## Player statistics

The current player snapshot is downloaded from Kaggle by default:

```text
hubertsidorowicz/football-players-stats-2025-2026
```

The historical event-based snapshot is downloaded from StatsBomb Open Data:

```text
https://github.com/statsbomb/open-data
```

StatsBomb data should be cited with the attribution requested by StatsBomb. Kaggle datasets should be cited with the dataset page and access date.

## Team aliases

The alias file is generated automatically from FIFA country codes, downloaded World Cup groups, and common national-team name variants. It is not a separate statistical data source.
