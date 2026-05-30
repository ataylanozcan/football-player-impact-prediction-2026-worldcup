"""Fully online data collection for the thesis pipeline.

The pipeline no longer requires manually prepared CSV inputs. By default it downloads:

1. International match results from martj42/international_results.
2. The 2026 World Cup groups and bracket slots from FIFA, with an online openfootball JSON fallback if FIFA renders client-side.
3. Player statistics from an online Kaggle dataset.
4. Historical player event snapshots from StatsBomb Open Data for the 2022 World Cup.
5. Team aliases derived from the downloaded online sources.

The script writes every extracted source to data/raw/source_log.csv so the thesis can
show provenance. It does not invent rows when an online source is unavailable. If the
required online data cannot be downloaded, the script stops with an error.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

RAW = Path("data/raw")
TEMPLATES = Path("data/templates")
OUTPUT = Path("output")
CONFIG = Path("data/config")
CACHE = Path("data/external")

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
FIFA_STANDINGS_URL = "https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/standings"
OPENFOOTBALL_WC2026_URL = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"
STATSBOMB_COMPETITIONS_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"
STATSBOMB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
DEFAULT_KAGGLE_DATASET = "hubertsidorowicz/football-players-stats-2025-2026"
DEFAULT_FIFA_RANKINGS_DATASET = "cashncarry/fifaworldranking"

SCHEMAS = {
    "matches.csv": [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "tournament",
        "neutral",
    ],
    "player_stats.csv": [
        "snapshot_date",
        "player",
        "team",
        "position",
        "minutes",
        "goals",
        "assists",
        "key_passes",
        "tackles",
        "interceptions",
        "pass_accuracy_pct",
        "market_value_eur",
        "league_strength",
        "national_minutes",
        "national_goals",
        "national_assists",
        "data_source",
        "source_url",
        "extraction_date",
    ],
    "team_aliases.csv": ["alias", "canonical"],
    "fifa_rankings.csv": ["date", "team", "fifa_rank", "fifa_points", "data_source", "source_url", "extraction_date"],
    "source_log.csv": [
        "file",
        "data_source",
        "source_url",
        "extraction_date",
        "licence_or_terms_note",
        "comments",
    ],
}

REQUIRED = {
    "matches.csv": {"date", "home_team", "away_team", "home_goals", "away_goals"},
    "player_stats.csv": {"player", "team", "position", "minutes"},
}

FIFA_CODE_MAP = {
    "ARG": "Argentina",
    "ALG": "Algeria",
    "AUS": "Australia",
    "AUT": "Austria",
    "BEL": "Belgium",
    "BIH": "Bosnia and Herzegovina",
    "BRA": "Brazil",
    "CAN": "Canada",
    "CIV": "Cote d'Ivoire",
    "CMR": "Cameroon",
    "COD": "Congo DR",
    "COL": "Colombia",
    "CPV": "Cabo Verde",
    "CRC": "Costa Rica",
    "CRO": "Croatia",
    "CUW": "Curacao",
    "CZE": "Czechia",
    "DEN": "Denmark",
    "ECU": "Ecuador",
    "EGY": "Egypt",
    "ENG": "England",
    "ESP": "Spain",
    "FRA": "France",
    "GER": "Germany",
    "GHA": "Ghana",
    "HAI": "Haiti",
    "IRN": "IR Iran",
    "IRQ": "Iraq",
    "IRL": "Republic of Ireland",
    "ITA": "Italy",
    "JOR": "Jordan",
    "JPN": "Japan",
    "KOR": "Korea Republic",
    "KSA": "Saudi Arabia",
    "MAR": "Morocco",
    "MEX": "Mexico",
    "NED": "Netherlands",
    "NOR": "Norway",
    "NZL": "New Zealand",
    "PAN": "Panama",
    "PAR": "Paraguay",
    "POL": "Poland",
    "POR": "Portugal",
    "QAT": "Qatar",
    "RSA": "South Africa",
    "SCO": "Scotland",
    "SEN": "Senegal",
    "SRB": "Serbia",
    "SUI": "Switzerland",
    "SWE": "Sweden",
    "TUN": "Tunisia",
    "TUR": "Turkiye",
    "URU": "Uruguay",
    "USA": "United States",
    "UZB": "Uzbekistan",
    "WAL": "Wales",
}

ALIASES = {
    "United States of America": "United States",
    "USA": "United States",
    "USMNT": "United States",
    "South Korea": "Korea Republic",
    "Korea, South": "Korea Republic",
    "Republic of Korea": "Korea Republic",
    "Iran": "IR Iran",
    "Turkey": "Turkiye",
    "Türkiye": "Turkiye",
    "Czech Republic": "Czechia",
    "Ivory Coast": "Cote d'Ivoire",
    "Cote d Ivoire": "Cote d'Ivoire",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Cape Verde": "Cabo Verde",
    "Curacao": "Curacao",
    "Curaçao": "Curacao",
    "DR Congo": "Congo DR",
    "Democratic Republic of the Congo": "Congo DR",
    "Bosnia": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Saudi Arabia": "Saudi Arabia",
}

LEAGUE_STRENGTH = {
    "Premier League": 1.12,
    "eng Premier League": 1.12,
    "La Liga": 1.08,
    "es La Liga": 1.08,
    "Bundesliga": 1.06,
    "de Bundesliga": 1.06,
    "Serie A": 1.05,
    "it Serie A": 1.05,
    "Ligue 1": 1.00,
    "fr Ligue 1": 1.00,
    "Champions League": 1.12,
    "Europa League": 1.04,
    "FIFA World Cup": 1.10,
}

COLUMN_CANDIDATES = {
    "player": ["player", "Player", "player_name", "Player Name", "name", "Name"],
    "team": [
        "nation",
        "Nation",
        "nationality",
        "Nationality",
        "country",
        "Country",
        "national_team",
        "National Team",
        "team",
        "Team",
        "squad",
        "Squad",
    ],
    "position": ["position", "Position", "pos", "Pos"],
    "minutes": ["minutes", "Minutes", "Min", "Mins", "Playing Time Min", "Playing Time Minutes", "90s"],
    "goals": ["goals", "Goals", "Gls", "Gls_standard", "G-PK"],
    "assists": ["assists", "Assists", "Ast", "Ast_standard", "Ast_stats_passing"],
    "key_passes": ["key_passes", "Key Passes", "KP", "KP_stats_passing"],
    "tackles": ["tackles", "Tackles", "Tkl", "Tkl_defense"],
    "interceptions": ["interceptions", "Interceptions", "Int", "Int_defense"],
    "pass_accuracy_pct": [
        "pass_accuracy_pct",
        "pass_accuracy",
        "Cmp%",
        "Cmp%_stats_passing",
        "Pass Completion %",
        "Pass_Cmp%",
    ],
    "market_value_eur": ["market_value_eur", "market_value", "Market Value", "Value", "value"],
    "league_strength": ["league_strength"],
    "national_minutes": ["national_minutes", "National Minutes"],
    "national_goals": ["national_goals", "National Goals"],
    "national_assists": ["national_assists", "National Assists"],
}


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def ensure_dirs() -> None:
    for d in [RAW, TEMPLATES, OUTPUT, CONFIG, CACHE, Path("data/processed"), Path("models")]:
        d.mkdir(parents=True, exist_ok=True)


def make_templates() -> None:
    ensure_dirs()
    for name, cols in SCHEMAS.items():
        pd.DataFrame(columns=cols).to_csv(TEMPLATES / name.replace(".csv", "_template.csv"), index=False)
    pd.DataFrame(columns=["group", "team"]).to_csv(TEMPLATES / "worldcup_2026_groups_template.csv", index=False)
    pd.DataFrame(columns=["match_id", "slot_1", "slot_2"]).to_csv(TEMPLATES / "worldcup_2026_r32_slots_template.csv", index=False)
    pd.DataFrame(columns=["stage", "match_id", "left_match_id", "right_match_id"]).to_csv(TEMPLATES / "worldcup_2026_knockout_edges_template.csv", index=False)
    print(f"Templates written to {TEMPLATES.resolve()}")


def append_source_log(file: str, data_source: str, source_url: str, licence_or_terms_note: str, comments: str) -> None:
    ensure_dirs()
    path = RAW / "source_log.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCHEMAS["source_log.csv"])
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "file": file,
                "data_source": data_source,
                "source_url": source_url,
                "extraction_date": today(),
                "licence_or_terms_note": licence_or_terms_note,
                "comments": comments,
            }
        )


def request_bytes(url: str, timeout: int = 90) -> bytes:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 thesis-research-pipeline/1.0"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


def read_json_url(url: str) -> Any:
    return json.loads(request_bytes(url).decode("utf-8"))


def read_csv_auto(source: Any) -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "latin1"]:
        try:
            return pd.read_csv(source, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(source)


def normalise_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def html_to_text(page: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", page, flags=re.I | re.S)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return normalise_spaces(text)


def first_existing_column(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    lookup = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name in df.columns:
            return name
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def parse_number(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null", "-"}:
        return 0.0
    text = text.replace(",", "").replace("%", "").replace(" ", "")
    multiplier = 1.0
    for prefix in ["EUR", "eur", "GBP", "gbp"]:
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text.startswith("€") or text.startswith("£") or text.startswith("$"):
        text = text[1:]
    if text.lower().endswith("m"):
        multiplier = 1_000_000.0
        text = text[:-1]
    elif text.lower().endswith("k"):
        multiplier = 1_000.0
        text = text[:-1]
    text = re.sub(r"[^0-9.\-]", "", text)
    if text in {"", ".", "-"}:
        return 0.0
    try:
        return float(text) * multiplier
    except ValueError:
        return 0.0


def normalise_team(value: Any) -> str:
    if value is None:
        return "Unknown"
    text = str(value).strip()
    if not text:
        return "Unknown"
    text = re.sub(r"^[a-z]{2}\s+", "", text, flags=re.IGNORECASE).strip()
    text = text.replace("\u00a0", " ")
    parts = re.split(r"[\s,/()]+", text)
    possible_codes = [p.upper() for p in parts if len(p) == 3 and p.isalpha()]
    for code in reversed(possible_codes):
        if code in FIFA_CODE_MAP:
            return FIFA_CODE_MAP[code]
    return ALIASES.get(text, text)


def infer_league_strength(df: pd.DataFrame) -> pd.Series:
    comp_col = first_existing_column(df, ["comp", "Comp", "competition", "Competition", "league", "League"])
    if comp_col is None:
        return pd.Series(1.0, index=df.index)
    return df[comp_col].map(lambda x: LEAGUE_STRENGTH.get(str(x).strip(), 1.0)).astype(float)


def download_matches() -> None:
    df = read_csv_auto(RESULTS_URL).rename(columns={"home_score": "home_goals", "away_score": "away_goals"})
    missing = REQUIRED["matches.csv"] - set(df.columns)
    if missing:
        raise RuntimeError(f"Downloaded match file missing columns: {sorted(missing)}")
    keep = [c for c in SCHEMAS["matches.csv"] if c in df.columns]
    df[keep].to_csv(RAW / "matches.csv", index=False)
    append_source_log(
        "matches.csv",
        "martj42/international_results",
        RESULTS_URL,
        "CC0-1.0 repository licence; community-maintained dataset",
        "Downloaded automatically by src/01_data_collection.py.",
    )
    print(f"Downloaded {len(df)} international match rows.")


def parse_fifa_groups(page_text: str) -> pd.DataFrame:
    groups: list[dict[str, str]] = []
    letters = list("ABCDEFGHIJKL")
    for i, letter in enumerate(letters):
        start_candidates = [m.start() for m in re.finditer(rf"Standings - Group {letter}\b", page_text)]
        if not start_candidates:
            start_candidates = [m.start() for m in re.finditer(rf"\bGroup {letter}\b", page_text)]
        if not start_candidates:
            continue
        start = start_candidates[0]
        if i + 1 < len(letters):
            next_match = re.search(rf"Standings - Group {letters[i + 1]}\b", page_text[start + 1:])
            end = start + 1 + next_match.start() if next_match else len(page_text)
        else:
            ko_match = re.search(r"Knockout bracket", page_text[start + 1:])
            end = start + 1 + ko_match.start() if ko_match else len(page_text)
        section = page_text[start:end]
        codes: list[str] = []
        for m in re.finditer(r"\b([A-Z]{3})\s+0\s+0\s+0\s+0\s+0\s+0\s+0\s+0\b", section):
            code = m.group(1)
            if code in FIFA_CODE_MAP and code not in codes:
                codes.append(code)
        if len(codes) < 4:
            for m in re.finditer(r"\b([A-Z]{3})\b", section):
                code = m.group(1)
                if code in FIFA_CODE_MAP and code not in codes:
                    codes.append(code)
                if len(codes) == 4:
                    break
        if len(codes) == 4:
            for code in codes[:4]:
                groups.append({"group": letter, "team": FIFA_CODE_MAP[code]})
    out = pd.DataFrame(groups)
    if out.empty or out["group"].nunique() != 12 or len(out) != 48:
        raise RuntimeError(f"Could not parse 12 groups and 48 teams from FIFA page; parsed rows={len(out)}.")
    return out


def slot_token(token: str) -> str:
    """Convert bracket placeholders such as 1A, 2B, 3A/B/C/D/F to internal slot names."""
    token = str(token).strip().upper().replace(" ", "")
    if re.fullmatch(r"1[A-L]", token):
        return f"winner:{token[1]}"
    if re.fullmatch(r"2[A-L]", token):
        return f"runner_up:{token[1]}"
    if token.startswith("3"):
        letters = re.findall(r"[A-L]", token[1:])
        if letters:
            return "third:" + "/".join(letters)
    raise ValueError(f"Unsupported World Cup bracket token: {token}")


def parse_fifa_r32(page_text: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for match_id in range(73, 89):
        pattern = rf"\bM{match_id}\s+\d{{2}}/\d{{2}}/\d{{4}}\s+\d{{1,2}}:\d{{2}}\s+([123][A-L]+)\s+([123][A-L]+)\b"
        m = re.search(pattern, page_text)
        if not m:
            continue
        rows.append({"match_id": match_id, "slot_1": slot_token(m.group(1)), "slot_2": slot_token(m.group(2))})
    out = pd.DataFrame(rows)
    if len(out) != 16:
        raise RuntimeError(f"Could not parse all 16 Round-of-32 slots from FIFA page; parsed rows={len(out)}.")
    return out


def parse_fifa_knockout_edges(page_text: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    stage_lookup = {}
    for mid in range(89, 97):
        stage_lookup[mid] = "round_of_16"
    for mid in range(97, 101):
        stage_lookup[mid] = "quarter_final"
    for mid in range(101, 103):
        stage_lookup[mid] = "semi_final"
    stage_lookup[104] = "final"
    for match_id, stage in stage_lookup.items():
        pattern = rf"\bM{match_id}\s+\d{{2}}/\d{{2}}/\d{{4}}\s+\d{{1,2}}:\d{{2}}\s+W(\d+)\s+W(\d+)\b"
        m = re.search(pattern, page_text)
        if not m:
            continue
        rows.append(
            {
                "stage": stage,
                "match_id": match_id,
                "left_match_id": int(m.group(1)),
                "right_match_id": int(m.group(2)),
            }
        )
    out = pd.DataFrame(rows)
    if len(out) != 15:
        raise RuntimeError(f"Could not parse all 15 knockout edges from FIFA page; parsed rows={len(out)}.")
    return out


def parse_openfootball_worldcup_config(raw_json: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse the openfootball 2026 World Cup JSON if FIFA's JavaScript page cannot be parsed.

    The FIFA page remains the preferred source, but it is sometimes rendered client-side.
    openfootball/worldcup.json mirrors the public 2026 fixture list in a simple JSON file,
    which makes it a useful online fallback for reproducible local runs.
    """
    data = json.loads(raw_json)
    matches = data.get("matches", [])
    if not isinstance(matches, list) or not matches:
        raise RuntimeError("openfootball 2026 JSON did not contain a non-empty matches list.")

    by_group: dict[str, list[str]] = {g: [] for g in list("ABCDEFGHIJKL")}
    for match in matches:
        group_name = str(match.get("group", "")).strip()
        group_match = re.search(r"Group\s+([A-L])", group_name, flags=re.IGNORECASE)
        if not group_match:
            continue
        group_letter = group_match.group(1).upper()
        for side in ("team1", "team2"):
            team = normalise_team(match.get(side, ""))
            if team and team != "Unknown" and team not in by_group[group_letter]:
                by_group[group_letter].append(team)

    group_rows: list[dict[str, str]] = []
    for group_letter in list("ABCDEFGHIJKL"):
        teams = by_group[group_letter]
        if len(teams) != 4:
            raise RuntimeError(
                f"openfootball fallback could not build Group {group_letter}; expected 4 teams, found {len(teams)}."
            )
        for team in teams:
            group_rows.append({"group": group_letter, "team": team})
    groups = pd.DataFrame(group_rows)

    r32_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    stage_lookup: dict[int, str] = {}
    stage_lookup.update({mid: "round_of_16" for mid in range(89, 97)})
    stage_lookup.update({mid: "quarter_final" for mid in range(97, 101)})
    stage_lookup.update({mid: "semi_final" for mid in range(101, 103)})
    stage_lookup[104] = "final"

    for match in matches:
        round_name = str(match.get("round", "")).strip().lower()
        match_id_raw = match.get("num")
        match_id = None
        if match_id_raw not in (None, ""):
            try:
                match_id = int(match_id_raw)
            except (TypeError, ValueError):
                match_id = None
        elif round_name == "final":
            match_id = 104

        if match_id is None:
            continue

        team1 = str(match.get("team1", "")).strip()
        team2 = str(match.get("team2", "")).strip()

        if 73 <= match_id <= 88:
            r32_rows.append({"match_id": match_id, "slot_1": slot_token(team1), "slot_2": slot_token(team2)})
        elif match_id in stage_lookup:
            left = re.fullmatch(r"W(\d+)", team1.upper())
            right = re.fullmatch(r"W(\d+)", team2.upper())
            if left and right:
                edge_rows.append(
                    {
                        "stage": stage_lookup[match_id],
                        "match_id": match_id,
                        "left_match_id": int(left.group(1)),
                        "right_match_id": int(right.group(1)),
                    }
                )

    r32 = pd.DataFrame(r32_rows).sort_values("match_id").reset_index(drop=True)
    edges = pd.DataFrame(edge_rows).sort_values("match_id").reset_index(drop=True)
    if len(r32) != 16:
        raise RuntimeError(f"openfootball fallback parsed {len(r32)} Round-of-32 rows instead of 16.")
    if len(edges) != 15:
        raise RuntimeError(f"openfootball fallback parsed {len(edges)} knockout edges instead of 15.")
    return groups, r32, edges


def download_worldcup_config() -> None:
    source_name = "FIFA World Cup 2026 official standings page"
    source_url = FIFA_STANDINGS_URL
    comments = "Groups, Round-of-32 slot patterns, and knockout match edges parsed online from FIFA standings/bracket page."
    try:
        page = request_bytes(FIFA_STANDINGS_URL).decode("utf-8", errors="ignore")
        text = html_to_text(page)
        groups = parse_fifa_groups(text)
        r32 = parse_fifa_r32(text)
        edges = parse_fifa_knockout_edges(text)
        print("Downloaded FIFA 2026 group, Round-of-32, and knockout-edge configuration.")
    except Exception as exc:
        print(f"FIFA standings parser warning: {exc}")
        print("Using online openfootball/worldcup.json fallback for the 2026 fixture and bracket configuration.")
        raw_json = request_bytes(OPENFOOTBALL_WC2026_URL).decode("utf-8", errors="ignore")
        groups, r32, edges = parse_openfootball_worldcup_config(raw_json)
        source_name = "openfootball/worldcup.json 2026 fixture JSON"
        source_url = OPENFOOTBALL_WC2026_URL
        comments = (
            "FIFA page was reachable but not parseable as static HTML on this run. "
            "The tournament configuration was downloaded online from the openfootball 2026 World Cup JSON fallback."
        )

    groups.to_csv(CONFIG / "worldcup_2026_groups.csv", index=False)
    r32.to_csv(CONFIG / "worldcup_2026_r32_slots.csv", index=False)
    edges.to_csv(CONFIG / "worldcup_2026_knockout_edges.csv", index=False)
    append_source_log(
        "worldcup_2026_groups.csv;worldcup_2026_r32_slots.csv;worldcup_2026_knockout_edges.csv",
        source_name,
        source_url,
        "Online tournament information source; verify source terms before publication.",
        comments,
    )
    print("World Cup 2026 tournament configuration written to data/config/.")


def build_online_aliases() -> None:
    rows = []
    for code, team in FIFA_CODE_MAP.items():
        rows.append({"alias": code, "canonical": team})
        rows.append({"alias": team, "canonical": team})
    for alias, canonical in ALIASES.items():
        rows.append({"alias": alias, "canonical": canonical})
    if (CONFIG / "worldcup_2026_groups.csv").exists():
        groups = pd.read_csv(CONFIG / "worldcup_2026_groups.csv")
        for team in groups.get("team", pd.Series(dtype=str)).dropna().unique():
            rows.append({"alias": team, "canonical": normalise_team(team)})
    pd.DataFrame(rows).drop_duplicates().to_csv(RAW / "team_aliases.csv", index=False)
    append_source_log(
        "team_aliases.csv",
        "Derived from FIFA online group configuration and FIFA team codes",
        FIFA_STANDINGS_URL,
        "Derived mapping; not a statistical dataset.",
        "Generated automatically to keep online sources using the same national-team names.",
    )
    print("Generated team aliases from online sources.")


def standardise_player_csv(df: pd.DataFrame, source_name: str, source_url: str, snapshot_date: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for target, candidates in COLUMN_CANDIDATES.items():
        col = first_existing_column(df, candidates)
        if col is None:
            out[target] = 0.0 if target not in {"player", "team", "position"} else ""
        else:
            out[target] = df[col]
    out["player"] = out["player"].astype(str).str.strip()
    out["team"] = out["team"].map(normalise_team)
    out["position"] = out["position"].astype(str).str.strip().replace({"": "MF", "nan": "MF"})
    numeric_cols = [
        "minutes",
        "goals",
        "assists",
        "key_passes",
        "tackles",
        "interceptions",
        "pass_accuracy_pct",
        "market_value_eur",
        "national_minutes",
        "national_goals",
        "national_assists",
    ]
    for c in numeric_cols:
        out[c] = out[c].map(parse_number)
    if first_existing_column(df, COLUMN_CANDIDATES["minutes"]) == "90s":
        out["minutes"] = out["minutes"] * 90.0
    league_col = first_existing_column(df, ["league_strength"])
    if league_col is None or (pd.to_numeric(out["league_strength"], errors="coerce").fillna(0) == 0).all():
        out["league_strength"] = infer_league_strength(df)
    else:
        out["league_strength"] = out["league_strength"].map(parse_number).replace(0, 1.0)
    out["snapshot_date"] = snapshot_date
    out["data_source"] = source_name
    out["source_url"] = source_url
    out["extraction_date"] = today()
    out = out[SCHEMAS["player_stats.csv"]]
    out = out[(out["player"] != "") & (out["team"] != "Unknown")]
    out = out[out["minutes"].fillna(0) > 0]
    return out.drop_duplicates(subset=["snapshot_date", "player", "team", "position"], keep="first")


def save_player_stats(df: pd.DataFrame, source_name: str, source_url: str, overwrite: bool, append: bool) -> None:
    if df.empty:
        raise RuntimeError(f"No usable player rows were produced from {source_name}.")
    target = RAW / "player_stats.csv"
    source_copy = RAW / f"player_stats_{re.sub(r'[^A-Za-z0-9]+', '_', source_name).strip('_').lower()}.csv"
    df.to_csv(source_copy, index=False)
    if append and target.exists():
        old = pd.read_csv(target)
        combined = pd.concat([old, df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["snapshot_date", "player", "team", "position"], keep="last")
        combined.to_csv(target, index=False)
        print(f"Appended {len(df)} online player rows; combined rows: {len(combined)}")
    elif overwrite or not target.exists():
        df.to_csv(target, index=False)
        print(f"Wrote {len(df)} online player rows to data/raw/player_stats.csv")
    else:
        raise RuntimeError("data/raw/player_stats.csv already exists. Auto-online mode overwrites or appends explicitly.")
    append_source_log(
        "player_stats.csv",
        source_name,
        source_url,
        "Online source. Check source page terms before final submission.",
        "Downloaded and mapped automatically by src/01_data_collection.py.",
    )


def choose_kaggle_csv(csv_files: list[Path], filename: str | None) -> Path:
    if filename:
        for f in csv_files:
            if f.name == filename:
                return f
        raise RuntimeError(f"File {filename} not found in Kaggle dataset. Available: {[f.name for f in csv_files]}")
    preferred = []
    for f in csv_files:
        name = f.name.lower()
        score = 0
        if "players_data_light" in name:
            score += 100
        if "players_data" in name:
            score += 80
        if "player" in name:
            score += 30
        score += min(f.stat().st_size / 1_000_000, 10)
        preferred.append((score, f))
    return max(preferred, key=lambda x: x[0])[1]


def download_kaggle_dataset(dataset: str) -> Path:
    """Download a Kaggle dataset using KaggleHub, with Kaggle API fallback.

    Some local Windows environments install incompatible kagglehub/kagglesdk
    combinations. The fallback keeps the pipeline fully online by using the
    official Kaggle API package when KaggleHub cannot be imported or executed.
    """
    hub_error = None
    try:
        import kagglehub  # type: ignore
        return Path(kagglehub.dataset_download(dataset))
    except Exception as exc:  # pragma: no cover - depends on local Kaggle packages
        hub_error = exc

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "KaggleHub failed and the Kaggle API fallback is not available. "
            "Run: .\.venv\Scripts\python.exe -m pip install kaggle. "
            f"KaggleHub error: {hub_error}. Kaggle API import error: {exc}"
        ) from exc

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset)
    dest = CACHE / "kaggle" / safe_name
    dest.mkdir(parents=True, exist_ok=True)
    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(dataset, path=str(dest), unzip=True, quiet=False)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "KaggleHub failed and Kaggle API fallback also failed. "
            "Check Kaggle login, dataset terms, and internet access. "
            f"KaggleHub error: {hub_error}. Kaggle API error: {exc}"
        ) from exc
    return dest


def download_kaggle_player_stats(dataset: str, filename: str | None, snapshot_date: str, overwrite: bool, append: bool) -> None:
    path = download_kaggle_dataset(dataset)
    csv_files = sorted(path.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in Kaggle dataset {dataset}")
    errors = []
    first_choice = choose_kaggle_csv(csv_files, filename)
    ordered = [first_choice] + [f for f in csv_files if f != first_choice]
    for selected in ordered:
        try:
            df = read_csv_auto(selected)
            mapped = standardise_player_csv(
                df,
                f"Kaggle dataset {dataset} file {selected.name}",
                f"https://www.kaggle.com/datasets/{dataset}",
                snapshot_date,
            )
            if len(mapped) >= 100:
                save_player_stats(mapped, "kaggle_player_statistics", f"https://www.kaggle.com/datasets/{dataset}", overwrite, append)
                return
            errors.append(f"{selected.name}: only {len(mapped)} mapped rows")
        except Exception as exc:
            errors.append(f"{selected.name}: {exc}")
    raise RuntimeError("Kaggle dataset downloaded, but no CSV could be mapped into player_stats.csv. " + " | ".join(errors[:5]))

def choose_ranking_csv(csv_files: list[Path], filename: str | None = None) -> Path:
    if filename:
        for f in csv_files:
            if f.name == filename:
                return f
        raise RuntimeError(f"File {filename} not found in ranking dataset. Available: {[f.name for f in csv_files]}")
    scored = []
    for f in csv_files:
        name = f.name.lower()
        score = 0
        if "fifa" in name:
            score += 40
        if "rank" in name:
            score += 60
        score += min(f.stat().st_size / 1_000_000, 10)
        scored.append((score, f))
    return max(scored, key=lambda x: x[0])[1]


def standardise_fifa_ranking_csv(df: pd.DataFrame, source_url: str) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}
    def find(names: list[str]) -> str | None:
        for n in names:
            if n in cols:
                return cols[n]
        for key, original in cols.items():
            if any(n in key for n in names):
                return original
        return None
    date_col = find(["date", "rank_date", "ranking_date"])
    team_col = find(["country_full", "team", "country", "name"])
    rank_col = find(["rank", "fifa_rank", "rank_total"])
    points_col = find(["total_points", "points", "fifa_points"])
    if not date_col or not team_col or not rank_col:
        raise RuntimeError("Ranking CSV does not contain recognisable date, team and rank columns.")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "team": df[team_col].map(normalise_team),
        "fifa_rank": pd.to_numeric(df[rank_col], errors="coerce"),
        "fifa_points": pd.to_numeric(df[points_col], errors="coerce") if points_col else pd.Series(0.0, index=df.index),
    })
    out = out.dropna(subset=["date", "team", "fifa_rank"]).copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["data_source"] = "Kaggle FIFA World Ranking dataset"
    out["source_url"] = source_url
    out["extraction_date"] = today()
    return out[SCHEMAS["fifa_rankings.csv"]].drop_duplicates(subset=["date", "team"], keep="last")


def download_kaggle_fifa_rankings(dataset: str, filename: str | None = None) -> None:
    path = download_kaggle_dataset(dataset)
    csv_files = sorted(path.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in Kaggle dataset {dataset}")
    selected = choose_ranking_csv(csv_files, filename)
    df = read_csv_auto(selected)
    source_url = f"https://www.kaggle.com/datasets/{dataset}"
    mapped = standardise_fifa_ranking_csv(df, source_url)
    if mapped.empty:
        raise RuntimeError("FIFA ranking dataset was downloaded but produced zero mapped rows.")
    mapped.to_csv(RAW / "fifa_rankings.csv", index=False)
    append_source_log(
        "fifa_rankings.csv",
        "kaggle_fifa_world_ranking",
        source_url,
        "Online Kaggle dataset. Check source page terms before final submission.",
        f"Mapped automatically from {selected.name}.",
    )


def statsbomb_position_group(name: str) -> str:
    t = str(name).lower()
    if "goalkeeper" in t:
        return "GK"
    if any(x in t for x in ["back", "center back", "centre back", "full back"]):
        return "DF"
    if "midfield" in t or "wing" in t:
        return "MF"
    if any(x in t for x in ["forward", "striker"]):
        return "FW"
    return "MF"


def empty_player_record(team: str, player: str) -> dict[str, Any]:
    return {
        "team": team,
        "player": player,
        "position": "MF",
        "minutes": 0.0,
        "goals": 0.0,
        "assists": 0.0,
        "key_passes": 0.0,
        "tackles": 0.0,
        "interceptions": 0.0,
        "passes": 0.0,
        "passes_complete": 0.0,
    }


def parse_statsbomb_match(match_id: int) -> dict[tuple[str, str], dict[str, Any]]:
    events = read_json_url(f"{STATSBOMB_BASE}/events/{match_id}.json")
    if not events:
        return {}
    max_minute = max(int(e.get("minute", 0) or 0) for e in events)
    match_end = max(90, max_minute + 1)
    starts: dict[tuple[str, str], int] = {}
    ends: dict[tuple[str, str], int] = {}
    positions: dict[tuple[str, str], str] = {}
    stats: dict[tuple[str, str], dict[str, Any]] = {}

    def ensure(team: str, player: str) -> dict[str, Any]:
        key = (team, player)
        if key not in stats:
            stats[key] = empty_player_record(team, player)
        return stats[key]

    for event in events:
        team = normalise_team(event.get("team", {}).get("name", ""))
        etype = event.get("type", {}).get("name", "")
        minute = int(event.get("minute", 0) or 0)
        if etype == "Starting XI":
            lineup = event.get("tactics", {}).get("lineup", [])
            for item in lineup:
                player = item.get("player", {}).get("name", "")
                if not player:
                    continue
                key = (team, player)
                starts[key] = 0
                ends.setdefault(key, match_end)
                positions[key] = statsbomb_position_group(item.get("position", {}).get("name", ""))
                ensure(team, player)["position"] = positions[key]
        elif etype == "Substitution":
            off_player = event.get("player", {}).get("name", "")
            repl = event.get("substitution", {}).get("replacement", {}).get("name", "")
            if off_player:
                key = (team, off_player)
                ends[key] = min(minute, match_end)
                ensure(team, off_player)
            if repl:
                key = (team, repl)
                starts[key] = min(minute, match_end)
                ends[key] = match_end
                ensure(team, repl)

    for event in events:
        team = normalise_team(event.get("team", {}).get("name", ""))
        player = event.get("player", {}).get("name", "")
        if not team or not player:
            continue
        s = ensure(team, player)
        etype = event.get("type", {}).get("name", "")
        if event.get("position", {}).get("name") and s.get("position") == "MF":
            s["position"] = statsbomb_position_group(event.get("position", {}).get("name", ""))
        if etype == "Shot" and event.get("shot", {}).get("outcome", {}).get("name") == "Goal":
            s["goals"] += 1
        elif etype == "Pass":
            s["passes"] += 1
            if "outcome" not in event.get("pass", {}):
                s["passes_complete"] += 1
            if event.get("pass", {}).get("shot_assist"):
                s["key_passes"] += 1
            if event.get("pass", {}).get("goal_assist"):
                s["assists"] += 1
                s["key_passes"] += 1
        elif etype == "Interception":
            s["interceptions"] += 1
        elif etype == "Duel" and event.get("duel", {}).get("type", {}).get("name") == "Tackle":
            s["tackles"] += 1
    for key, start in starts.items():
        end = ends.get(key, match_end)
        stats.setdefault(key, empty_player_record(key[0], key[1]))["minutes"] += max(0, end - start)
        if key in positions:
            stats[key]["position"] = positions[key]
    return stats


def snapshot_from_cumulative(cumulative: dict[tuple[str, str], dict[str, Any]], snapshot_date: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (_, _), s in cumulative.items():
        minutes = float(s.get("minutes", 0.0))
        if minutes <= 0:
            continue
        passes = float(s.get("passes", 0.0))
        complete = float(s.get("passes_complete", 0.0))
        rows.append(
            {
                "snapshot_date": snapshot_date,
                "player": s.get("player", ""),
                "team": normalise_team(s.get("team", "")),
                "position": s.get("position", "MF"),
                "minutes": minutes,
                "goals": s.get("goals", 0.0),
                "assists": s.get("assists", 0.0),
                "key_passes": s.get("key_passes", 0.0),
                "tackles": s.get("tackles", 0.0),
                "interceptions": s.get("interceptions", 0.0),
                "pass_accuracy_pct": complete / passes * 100.0 if passes else 0.0,
                "market_value_eur": 0.0,
                "league_strength": 1.10,
                "national_minutes": minutes,
                "national_goals": s.get("goals", 0.0),
                "national_assists": s.get("assists", 0.0),
                "data_source": "StatsBomb Open Data, FIFA World Cup 2022 cumulative snapshots",
                "source_url": "https://github.com/statsbomb/open-data",
                "extraction_date": today(),
            }
        )
    return rows


def merge_match_stats(cumulative: dict[tuple[str, str], dict[str, Any]], match_stats: dict[tuple[str, str], dict[str, Any]]) -> None:
    for key, s in match_stats.items():
        if key not in cumulative:
            cumulative[key] = empty_player_record(s.get("team", key[0]), s.get("player", key[1]))
        cur = cumulative[key]
        cur["position"] = s.get("position", cur.get("position", "MF"))
        for field in ["minutes", "goals", "assists", "key_passes", "tackles", "interceptions", "passes", "passes_complete"]:
            cur[field] = float(cur.get(field, 0.0)) + float(s.get(field, 0.0))


def download_statsbomb_wc2022(overwrite: bool, append: bool) -> None:
    comps = read_json_url(STATSBOMB_COMPETITIONS_URL)
    selected = None
    for c in comps:
        if c.get("competition_name") == "FIFA World Cup" and str(c.get("season_name")) == "2022":
            selected = c
            break
    if selected is None:
        raise RuntimeError("Could not find FIFA World Cup 2022 in StatsBomb competitions.json")
    comp_id = selected["competition_id"]
    season_id = selected["season_id"]
    matches = read_json_url(f"{STATSBOMB_BASE}/matches/{comp_id}/{season_id}.json")
    matches = sorted(matches, key=lambda m: (m.get("match_date", ""), m.get("match_id", 0)))
    cumulative: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for m in matches:
        match_date = pd.to_datetime(m.get("match_date")).date()
        snapshot_date = (match_date - timedelta(days=1)).isoformat()
        rows.extend(snapshot_from_cumulative(cumulative, snapshot_date))
        match_stats = parse_statsbomb_match(int(m["match_id"]))
        merge_match_stats(cumulative, match_stats)
    rows.extend(snapshot_from_cumulative(cumulative, pd.to_datetime(matches[-1].get("match_date")).date().isoformat()))
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("StatsBomb download completed but produced no player rows")
    df = df[SCHEMAS["player_stats.csv"]].drop_duplicates(
        subset=["snapshot_date", "player", "team", "position"], keep="last"
    )
    save_player_stats(df, "statsbomb_wc2022", "https://github.com/statsbomb/open-data", overwrite, append)


def write_pipeline_metadata(args: argparse.Namespace) -> None:
    """Record the run-level dates used by later pipeline stages.

    The preprocessing step uses analysis_cutoff_date to avoid training on scheduled
    fixtures that online sources sometimes publish with placeholder 0-0 scores.
    """
    ensure_dirs()
    metadata = {
        "snapshot_date": str(args.snapshot_date),
        "analysis_cutoff_date": str(args.snapshot_date),
        "created_utc": today(),
        "note": "Matches after analysis_cutoff_date are excluded from model training to prevent future-fixture leakage.",
    }
    (RAW / "pipeline_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def reset_online_outputs() -> None:
    for path in [
        RAW / "matches.csv",
        RAW / "player_stats.csv",
        RAW / "team_aliases.csv",
        RAW / "source_log.csv",
        CONFIG / "worldcup_2026_groups.csv",
        CONFIG / "worldcup_2026_r32_slots.csv",
        CONFIG / "worldcup_2026_knockout_edges.csv",
        RAW / "pipeline_metadata.json",
        RAW / "fifa_rankings.csv",
    ]:
        if path.exists():
            path.unlink()


def auto_online_download(args: argparse.Namespace) -> None:
    if not args.keep_existing:
        reset_online_outputs()
    write_pipeline_metadata(args)
    errors: list[str] = []
    download_matches()
    download_worldcup_config()
    build_online_aliases()

    if not args.skip_fifa_rankings:
        try:
            download_kaggle_fifa_rankings(args.fifa_rankings_dataset, args.fifa_rankings_file)
        except Exception as exc:
            errors.append(f"FIFA ranking download failed: {exc}")
            print(f"WARNING: FIFA ranking download failed: {exc}")

    player_rows_before = 0
    if not args.skip_statsbomb:
        try:
            download_statsbomb_wc2022(overwrite=True, append=False)
            player_rows_before = len(pd.read_csv(RAW / "player_stats.csv"))
        except Exception as exc:
            errors.append(f"StatsBomb player snapshots failed: {exc}")
            print(f"WARNING: StatsBomb player snapshots failed: {exc}")

    if not args.skip_kaggle:
        try:
            append = (RAW / "player_stats.csv").exists()
            overwrite = not append
            download_kaggle_player_stats(
                args.kaggle_dataset,
                args.kaggle_file,
                args.snapshot_date,
                overwrite=overwrite,
                append=append,
            )
        except Exception as exc:
            errors.append(f"Kaggle player statistics failed: {exc}")
            print(f"WARNING: Kaggle player statistics failed: {exc}")
            if args.require_kaggle:
                raise

    if not (RAW / "player_stats.csv").exists():
        raise SystemExit("No online player statistics could be collected. " + " | ".join(errors))
    rows_after = len(pd.read_csv(RAW / "player_stats.csv"))
    if rows_after == 0:
        raise SystemExit("Online player statistics file exists but has zero rows. " + " | ".join(errors))
    print(f"Online data collection finished. Player rows before Kaggle append: {player_rows_before}; final rows: {rows_after}.")


def validate(strict: bool) -> bool:
    problems: list[str] = []
    for name, required in REQUIRED.items():
        path = RAW / name
        if not path.exists():
            problems.append(f"Missing required online file: {path}")
            continue
        try:
            cols = set(pd.read_csv(path, nrows=5).columns)
        except Exception as exc:
            problems.append(f"Cannot read {path}: {exc}")
            continue
        missing = required - cols
        if missing:
            problems.append(f"{path} missing columns: {sorted(missing)}")
    for path in [CONFIG / "worldcup_2026_groups.csv", CONFIG / "worldcup_2026_r32_slots.csv", CONFIG / "worldcup_2026_knockout_edges.csv", RAW / "team_aliases.csv"]:
        if not path.exists():
            problems.append(f"Missing generated online configuration file: {path}")
    OUTPUT.mkdir(exist_ok=True)
    text = ["# Data contract status", ""]
    if problems:
        text += [f"- {p}" for p in problems]
    else:
        text.append("All required online files are present.")
    (OUTPUT / "data_contract_status.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    if problems and strict:
        raise SystemExit("Online data validation failed. Re-run python run_pipeline.py with internet access.\n" + "\n".join(problems))
    for p in problems:
        print("-", p)
    return not problems


def write_source_audit() -> None:
    OUTPUT.mkdir(exist_ok=True)
    lines = ["# Online source registry status", ""]
    log = RAW / "source_log.csv"
    if log.exists():
        df = pd.read_csv(log)
        lines.append(f"Source log found: {log}")
        lines.append("")
        for _, row in df.iterrows():
            lines.append(f"- {row.get('file', '')}: {row.get('data_source', '')} | {row.get('source_url', '')}")
    else:
        lines.append("No source log found. Online collection did not complete.")
    (OUTPUT / "source_registry_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-online", action="store_true", help="Download all required data from online sources.")
    parser.add_argument("--make-templates-only", action="store_true", help="Only write blank templates for documentation.")
    parser.add_argument("--skip-kaggle", action="store_true", help="Do not use the online Kaggle player-statistics source.")
    parser.add_argument("--skip-statsbomb", action="store_true", help="Do not use StatsBomb Open Data snapshots.")
    parser.add_argument("--skip-fifa-rankings", action="store_true", help="Do not use the online Kaggle FIFA ranking dataset.")
    parser.add_argument("--require-kaggle", action="store_true", help="Stop if the Kaggle player dataset cannot be downloaded.")
    parser.add_argument("--kaggle-dataset", default=DEFAULT_KAGGLE_DATASET, help="Online Kaggle dataset slug.")
    parser.add_argument("--kaggle-file", default=None, help="Optional exact CSV file name inside the Kaggle dataset.")
    parser.add_argument("--fifa-rankings-dataset", default=DEFAULT_FIFA_RANKINGS_DATASET, help="Online Kaggle dataset slug for FIFA ranking history.")
    parser.add_argument("--fifa-rankings-file", default=None, help="Optional exact CSV file name inside the FIFA ranking dataset.")
    parser.add_argument("--snapshot-date", default=today(), help="Snapshot date for current online player statistics, YYYY-MM-DD.")
    parser.add_argument("--keep-existing", action="store_true", help="Do not remove existing raw files before online download.")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)

    make_templates()
    if args.make_templates_only:
        write_source_audit()
        return 0
    if args.auto_online:
        auto_online_download(args)
    validate(args.strict)
    write_source_audit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
