"""Feature engineering for the World Cup prediction pipeline.

The module builds Player Impact Score, team snapshot features, chronological ELO,
recent form, optional FIFA ranking features and leakage-safe match-level training
rows. Future scheduled fixtures are excluded from training by the cutoff date.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import json
import math
import numpy as np
import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
MATCH_REQUIRED = {"date", "home_team", "away_team", "home_goals", "away_goals"}
PLAYER_REQUIRED = {"player", "team", "position", "minutes"}

PIS_BASES = [
    "avg_pis", "median_pis", "max_pis", "top5_pis", "squad_value",
    "avg_pass_accuracy", "pressing_intensity", "interceptions_p90", "key_passes_p90",
    "goals_p90", "national_minutes", "national_goals_p90", "national_assists_p90",
    "available_players", "availability_rate", "top11_available_pis", "squad_depth_pis",
    "avg_age", "u23_count", "over30_count", "experience_index", "fw_pis", "mf_pis",
    "df_pis", "gk_pis", "position_balance", "fifa_rank", "fifa_points"
]

POSITION_WEIGHTS = {
    "FW": {"goals_p90": .26, "assists_p90": .13, "key_passes_p90": .12, "tackles_p90": .05, "interceptions_p90": .03, "pass_accuracy": .08, "market_value_eur": .09, "national_minutes": .08, "national_goals_p90": .11, "national_assists_p90": .05},
    "MF": {"goals_p90": .10, "assists_p90": .15, "key_passes_p90": .18, "tackles_p90": .14, "interceptions_p90": .11, "pass_accuracy": .14, "market_value_eur": .06, "national_minutes": .06, "national_goals_p90": .03, "national_assists_p90": .03},
    "DF": {"goals_p90": .04, "assists_p90": .05, "key_passes_p90": .06, "tackles_p90": .22, "interceptions_p90": .22, "pass_accuracy": .13, "market_value_eur": .08, "national_minutes": .10, "national_goals_p90": .02, "national_assists_p90": .02},
    "GK": {"goals_p90": .00, "assists_p90": .01, "key_passes_p90": .01, "tackles_p90": .03, "interceptions_p90": .06, "pass_accuracy": .20, "market_value_eur": .12, "national_minutes": .37, "national_goals_p90": .00, "national_assists_p90": .00},
}

LEAGUE_STRENGTH_MAP = {
    "premier league": 1.12,
    "la liga": 1.10,
    "serie a": 1.08,
    "bundesliga": 1.08,
    "ligue 1": 1.04,
    "eredivisie": 0.98,
    "primeira liga": 0.98,
    "championship": 0.92,
    "mls": 0.90,
    "super lig": 0.90,
}


def pos_group(x) -> str:
    t = str(x).upper()
    if "GK" in t or "GOAL" in t:
        return "GK"
    if any(k in t for k in ["DF", "DEF", "CB", "LB", "RB", "WB"]):
        return "DF"
    if any(k in t for k in ["MF", "MID", "CM", "DM", "AM"]):
        return "MF"
    if any(k in t for k in ["FW", "FOR", "ST", "CF", "LW", "RW"]):
        return "FW"
    return "MF"


def num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def norm10(s: pd.Series, log: bool = False) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0).clip(lower=0)
    if log:
        x = np.log1p(x)
    cap = x[x > 0].quantile(.95) if (x > 0).any() else 0
    if not np.isfinite(cap) or cap <= 0:
        return pd.Series(0.0, index=s.index)
    return (x.clip(upper=cap) / cap * 10).fillna(0)


def group_norm10(df: pd.DataFrame, value_col: str, group_col: str = "position_group", log: bool = False) -> pd.Series:
    out = pd.Series(0.0, index=df.index, dtype=float)
    for _, idx in df.groupby(group_col).groups.items():
        out.loc[idx] = norm10(df.loc[idx, value_col], log=log)
    return out


def clean_team(x) -> str:
    m = {"USA": "United States", "United States of America": "United States", "South Korea": "Korea Republic", "Iran": "IR Iran", "Bosnia": "Bosnia and Herzegovina", "Turkey": "Turkiye", "Türkiye": "Turkiye", "Czech Republic": "Czechia", "Ivory Coast": "Cote d'Ivoire", "Côte d'Ivoire": "Cote d'Ivoire", "Cape Verde": "Cabo Verde", "DR Congo": "Congo DR"}
    return m.get(str(x).strip(), str(x).strip())


def apply_aliases(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    path = RAW / "team_aliases.csv"
    aliases = {}
    if path.exists():
        a = pd.read_csv(path)
        if {"alias", "canonical"}.issubset(a.columns):
            aliases = dict(zip(a["alias"].map(clean_team), a["canonical"].map(clean_team)))
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(lambda v: aliases.get(clean_team(v), clean_team(v)))
    return out


def metadata_cutoff_date(raw_path: Path) -> pd.Timestamp:
    meta_path = raw_path / "pipeline_metadata.json"
    if meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            value = data.get("analysis_cutoff_date") or data.get("snapshot_date")
            if value:
                parsed = pd.to_datetime(value, errors="coerce")
                if pd.notna(parsed):
                    return parsed.normalize()
        except Exception:
            pass
    return pd.Timestamp.utcnow().tz_localize(None).normalize()


def tournament_importance(tournament: object) -> float:
    t = str(tournament).lower()
    if "world cup" in t and "qual" not in t:
        return 1.60
    if "continental" in t or "euro" in t or "copa" in t or "africa cup" in t or "asian cup" in t or "gold cup" in t:
        return 1.25
    if "qual" in t:
        return 1.10
    if "friendly" in t:
        return 0.70
    return 1.00


def availability_flag(row: pd.Series) -> int:
    for col in ["available", "selected", "in_squad", "is_available"]:
        if col in row.index:
            val = str(row[col]).strip().lower()
            if val in ["0", "false", "no", "n", "out"]:
                return 0
            if val in ["1", "true", "yes", "y", "available", "fit"]:
                return 1
    for col in ["injury_status", "status"]:
        if col in row.index:
            val = str(row[col]).strip().lower()
            if val and val not in ["nan", "none", "fit", "available", "ok", "healthy"]:
                return 0
    return 1


@dataclass
class FeatureEngineer:
    raw: Path = RAW
    processed: Path = PROCESSED
    k: float = 32.0
    home_adv: float = 60.0
    cutoff_date: pd.Timestamp | None = None
    report: dict = field(default_factory=dict)

    def load_matches(self) -> pd.DataFrame:
        df = pd.read_csv(self.raw / "matches.csv")
        missing = MATCH_REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"matches.csv missing {sorted(missing)}")
        df = apply_aliases(df, ["home_team", "away_team"])
        if "match_id" in df.columns:
            df = df.drop(columns=["match_id"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["home_goals"] = num(df, "home_goals").astype(int)
        df["away_goals"] = num(df, "away_goals").astype(int)
        df["neutral"] = df.get("neutral", False)
        df["neutral"] = df["neutral"].astype(str).str.lower().isin(["true", "1", "yes"])
        df["tournament"] = df.get("tournament", "Unknown")
        df = df.dropna(subset=["date", "home_team", "away_team"]).sort_values("date").reset_index(drop=True)
        cutoff = self.cutoff_date if self.cutoff_date is not None else metadata_cutoff_date(self.raw)
        cutoff = pd.to_datetime(cutoff, errors="coerce")
        if pd.isna(cutoff):
            cutoff = pd.Timestamp.utcnow().tz_localize(None).normalize()
        else:
            cutoff = cutoff.normalize()
        before = len(df)
        future_mask = df["date"] > cutoff
        future_placeholder_mask = future_mask & (df["home_goals"].eq(0)) & (df["away_goals"].eq(0))
        self.report["analysis_cutoff_date"] = cutoff.strftime("%Y-%m-%d")
        self.report["match_rows_downloaded"] = int(before)
        self.report["future_rows_removed_from_training"] = int(future_mask.sum())
        self.report["future_zero_zero_placeholder_rows_removed"] = int(future_placeholder_mask.sum())
        if future_mask.any():
            self.report["latest_removed_match_date"] = df.loc[future_mask, "date"].max().strftime("%Y-%m-%d")
        df = df.loc[~future_mask].copy().reset_index(drop=True)
        self.report["match_rows_after_cutoff_filter"] = int(len(df))
        df.insert(0, "match_id", range(len(df)))
        return df

    def load_players(self) -> pd.DataFrame:
        df = pd.read_csv(self.raw / "player_stats.csv")
        missing = PLAYER_REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"player_stats.csv missing {sorted(missing)}")
        df = apply_aliases(df, ["team"])
        if "snapshot_date" not in df.columns:
            df["snapshot_date"] = pd.Timestamp("2026-06-01")
            self.report["current_only_player_snapshot"] = True
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce").fillna(pd.Timestamp("2026-06-01"))
        df["position_group"] = df["position"].map(pos_group)
        return df

    def load_fifa_rankings(self) -> pd.DataFrame:
        path = self.raw / "fifa_rankings.csv"
        if not path.exists():
            self.report["fifa_rankings_used"] = False
            return pd.DataFrame(columns=["date", "team", "fifa_rank", "fifa_points"])
        df = pd.read_csv(path)
        date_col = next((c for c in ["date", "rank_date", "ranking_date"] if c in df.columns), None)
        team_col = next((c for c in ["team", "country_full", "country_abrv", "country"] if c in df.columns), None)
        rank_col = next((c for c in ["rank", "fifa_rank", "rank_total"] if c in df.columns), None)
        pts_col = next((c for c in ["points", "total_points", "fifa_points"] if c in df.columns), None)
        if not date_col or not team_col or not rank_col:
            self.report["fifa_rankings_used"] = False
            self.report["fifa_rankings_warning"] = "Could not map required ranking columns."
            return pd.DataFrame(columns=["date", "team", "fifa_rank", "fifa_points"])
        out = pd.DataFrame({
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "team": df[team_col].map(clean_team),
            "fifa_rank": pd.to_numeric(df[rank_col], errors="coerce"),
            "fifa_points": pd.to_numeric(df[pts_col], errors="coerce") if pts_col else np.nan,
        }).dropna(subset=["date", "team", "fifa_rank"])
        if out.empty:
            self.report["fifa_rankings_used"] = False
            return out
        self.report["fifa_rankings_used"] = True
        self.report["fifa_ranking_rows"] = int(len(out))
        return out.sort_values("date")

    def calculate_pis(self, players: pd.DataFrame) -> pd.DataFrame:
        df = players.copy()
        minutes = num(df, "minutes").replace(0, np.nan)
        natmin = num(df, "national_minutes").replace(0, np.nan)
        for c in ["goals", "assists", "key_passes", "tackles", "interceptions"]:
            df[c] = num(df, c)
            df[f"{c}_p90"] = (df[c] / minutes * 90).replace([np.inf, -np.inf], np.nan).fillna(0)
        df["national_minutes"] = num(df, "national_minutes")
        df["national_goals"] = num(df, "national_goals")
        df["national_assists"] = num(df, "national_assists")
        df["national_goals_p90"] = (df["national_goals"] / natmin * 90).replace([np.inf, -np.inf], np.nan).fillna(0)
        df["national_assists_p90"] = (df["national_assists"] / natmin * 90).replace([np.inf, -np.inf], np.nan).fillna(0)
        acc_col = "pass_accuracy_pct" if "pass_accuracy_pct" in df.columns else "pass_accuracy"
        df["pass_accuracy"] = num(df, acc_col)
        df["pass_accuracy"] = np.where(df["pass_accuracy"] > 1.5, df["pass_accuracy"] / 100.0, df["pass_accuracy"])
        df["pass_accuracy"] = pd.Series(df["pass_accuracy"]).clip(0, 1)
        df["market_value_eur"] = num(df, "market_value_eur")
        if "league_strength" in df.columns:
            df["league_strength"] = num(df, "league_strength", 1.0).replace(0, 1.0).clip(.5, 1.5)
        else:
            league = df.get("league", df.get("competition", pd.Series("", index=df.index))).astype(str).str.lower()
            df["league_strength"] = league.map(lambda v: next((score for key, score in LEAGUE_STRENGTH_MAP.items() if key in v), 1.0)).astype(float)
        df["age"] = num(df, "age", np.nan)
        df["available"] = df.apply(availability_flag, axis=1)
        metrics = sorted({m for w in POSITION_WEIGHTS.values() for m in w})
        for m in metrics:
            df[f"{m}_norm"] = group_norm10(df, m, log=(m == "market_value_eur"))
        scores = []
        for _, r in df.iterrows():
            raw = sum(w * float(r.get(f"{m}_norm", 0)) for m, w in POSITION_WEIGHTS[r["position_group"]].items())
            reliability = min(1.0, max(0.35, math.sqrt(max(float(r["minutes"]), 0.0) / 900.0)))
            avail = 1.0 if int(r.get("available", 1)) else 0.35
            scores.append(float(np.clip(raw * float(r["league_strength"]) * reliability * avail, 0, 10)))
        df["PIS"] = scores
        return df

    def team_snapshots(self, pis: pd.DataFrame, rankings: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (team, snap), g in pis.groupby(["team", "snapshot_date"]):
            top = g.sort_values("PIS", ascending=False)
            available = top[top["available"] == 1]
            xi = available.head(11) if len(available) >= 7 else top.head(11)
            squad = top.head(23)
            by_pos = {p: float(squad.loc[squad["position_group"] == p, "PIS"].mean()) if (squad["position_group"] == p).any() else 0.0 for p in ["FW", "MF", "DF", "GK"]}
            if rankings is not None and not rankings.empty:
                r = rankings[(rankings["team"] == team) & (rankings["date"] <= snap)].tail(1)
                fifa_rank = float(r.iloc[0]["fifa_rank"]) if not r.empty else np.nan
                fifa_points = float(r.iloc[0].get("fifa_points", np.nan)) if not r.empty else np.nan
            else:
                fifa_rank = np.nan
                fifa_points = np.nan
            position_values = [by_pos["FW"], by_pos["MF"], by_pos["DF"], by_pos["GK"]]
            rows.append({
                "team": team,
                "snapshot_date": snap,
                "avg_pis": xi["PIS"].mean(),
                "median_pis": squad["PIS"].median(),
                "max_pis": squad["PIS"].max(),
                "top5_pis": top.head(5)["PIS"].mean(),
                "squad_value": squad["market_value_eur"].sum(),
                "avg_pass_accuracy": xi["pass_accuracy"].mean(),
                "pressing_intensity": (xi["tackles_p90"] + xi["interceptions_p90"]).mean(),
                "interceptions_p90": xi["interceptions_p90"].mean(),
                "key_passes_p90": xi["key_passes_p90"].mean(),
                "goals_p90": xi["goals_p90"].mean(),
                "national_minutes": squad["national_minutes"].mean(),
                "national_goals_p90": squad["national_goals_p90"].mean(),
                "national_assists_p90": squad["national_assists_p90"].mean(),
                "available_players": int(squad["available"].sum()),
                "availability_rate": float(squad["available"].mean()) if len(squad) else 0.0,
                "top11_available_pis": available.head(11)["PIS"].mean() if not available.empty else 0.0,
                "squad_depth_pis": top.iloc[11:23]["PIS"].mean() if len(top) > 11 else 0.0,
                "avg_age": squad["age"].mean(),
                "u23_count": int((squad["age"] <= 23).sum()) if squad["age"].notna().any() else 0,
                "over30_count": int((squad["age"] >= 30).sum()) if squad["age"].notna().any() else 0,
                "experience_index": np.log1p(squad["national_minutes"].sum()),
                "fw_pis": by_pos["FW"],
                "mf_pis": by_pos["MF"],
                "df_pis": by_pos["DF"],
                "gk_pis": by_pos["GK"],
                "position_balance": float(np.nanstd(position_values)),
                "fifa_rank": fifa_rank,
                "fifa_points": fifa_points,
            })
        return pd.DataFrame(rows).fillna(0)

    def elo(self, matches: pd.DataFrame):
        ratings = {}
        rows = []
        for _, m in matches.sort_values("date").iterrows():
            h, a = m["home_team"], m["away_team"]
            rh, ra = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
            adv = 0 if bool(m["neutral"]) else self.home_adv
            exp = 1 / (1 + 10 ** ((ra - (rh + adv)) / 400))
            hg, ag = int(m["home_goals"]), int(m["away_goals"])
            res = 1 if hg > ag else .5 if hg == ag else 0
            importance = tournament_importance(m.get("tournament", ""))
            rows.append({**m.to_dict(), "home_elo_pre": rh, "away_elo_pre": ra, "elo_diff": rh + adv - ra, "elo_expected_home": exp, "elo_importance": importance})
            margin = 1 if abs(hg - ag) <= 1 else math.log(abs(hg - ag) + 1)
            k_eff = self.k * importance
            ratings[h] = rh + k_eff * margin * (res - exp)
            ratings[a] = ra + k_eff * margin * ((1 - res) - (1 - exp))
        cur = pd.DataFrame([{"team": t, "elo": r} for t, r in ratings.items()])
        return pd.DataFrame(rows), cur

    def form(self, matches: pd.DataFrame, window: int = 5):
        hist = defaultdict(lambda: deque(maxlen=window))
        rows = []
        def summ(team):
            x = list(hist[team])
            if not x:
                return {"form_points_5": 0, "form_win_rate_5": 0, "form_goals_for_5": 0, "form_goals_against_5": 0, "form_goal_diff_5": 0}
            gf = np.mean([r["gf"] for r in x])
            ga = np.mean([r["ga"] for r in x])
            return {"form_points_5": np.mean([r["pts"] for r in x]), "form_win_rate_5": np.mean([r["pts"] == 3 for r in x]), "form_goals_for_5": gf, "form_goals_against_5": ga, "form_goal_diff_5": gf - ga}
        for _, m in matches.sort_values("date").iterrows():
            h, a = m["home_team"], m["away_team"]
            hs, as_ = summ(h), summ(a)
            row = m.to_dict()
            for k, v in hs.items():
                row["home_" + k] = v
            for k, v in as_.items():
                row["away_" + k] = v
                row["diff_" + k] = hs[k] - v
            rows.append(row)
            hg, ag = int(m["home_goals"]), int(m["away_goals"])
            hp = 3 if hg > ag else 1 if hg == ag else 0
            ap = 3 if ag > hg else 1 if hg == ag else 0
            hist[h].append({"gf": hg, "ga": ag, "pts": hp})
            hist[a].append({"gf": ag, "ga": hg, "pts": ap})
        current = pd.DataFrame([{"team": t, **summ(t)} for t in hist])
        return pd.DataFrame(rows), current

    def attach_pis(self, matches: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
        rows = []
        snaps = snaps.sort_values("snapshot_date")
        for _, m in matches.iterrows():
            row = m.to_dict()
            available = True
            for side, team_col in [("home", "home_team"), ("away", "away_team")]:
                s = snaps[(snaps["team"] == m[team_col]) & (snaps["snapshot_date"] <= m["date"])].tail(1)
                if s.empty:
                    available = False
                    values = {b: 0 for b in PIS_BASES}
                else:
                    values = s.iloc[0].to_dict()
                for b in PIS_BASES:
                    row[f"{side}_{b}"] = float(values.get(b, 0))
            for b in PIS_BASES:
                row[f"diff_{b}"] = row[f"home_{b}"] - row[f"away_{b}"]
            row["both_have_pis_snapshot"] = 1 if available else 0
            rows.append(row)
        return pd.DataFrame(rows)

    def targets(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["target"] = np.select([out.home_goals > out.away_goals, out.home_goals == out.away_goals], [2, 1], default=0).astype(int)
        return out

    def run(self):
        self.processed.mkdir(parents=True, exist_ok=True)
        matches = self.load_matches()
        players = self.load_players()
        rankings = self.load_fifa_rankings()
        pis = self.calculate_pis(players)
        snaps = self.team_snapshots(pis, rankings)
        elo_df, elo_cur = self.elo(matches)
        form_df, form_cur = self.form(elo_df)
        feats = self.targets(self.attach_pis(form_df, snaps))
        current = snaps.sort_values("snapshot_date").groupby("team", as_index=False).tail(1).merge(elo_cur, on="team", how="outer").merge(form_cur, on="team", how="outer").fillna({"elo": 1500}).fillna(0)
        for df in [pis, snaps, feats, current]:
            for c in df.select_dtypes(include=["datetime64[ns]"]).columns:
                df[c] = df[c].dt.strftime("%Y-%m-%d")
        pis.to_csv(self.processed / "player_pis.csv", index=False)
        snaps.to_csv(self.processed / "team_snapshot_features.csv", index=False)
        current.to_csv(self.processed / "team_features_current.csv", index=False)
        feats.to_csv(self.processed / "match_features.csv", index=False)
        elo_cur.to_csv(self.processed / "current_elo.csv", index=False)
        form_cur.to_csv(self.processed / "current_form.csv", index=False)
        (self.processed / "preprocessing_report.json").write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        print(f"Saved {len(feats)} match feature rows and {len(pis)} player PIS rows.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff-date", default=None, help="Last match date allowed in training data, YYYY-MM-DD. Defaults to pipeline metadata or today.")
    args = parser.parse_args(argv)
    cutoff = pd.to_datetime(args.cutoff_date, errors="coerce") if args.cutoff_date else None
    FeatureEngineer(cutoff_date=cutoff).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
