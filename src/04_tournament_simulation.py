"""Model-based Monte Carlo simulation for the 2026 World Cup.

The tournament structure is not hard-coded in this module. It is read from files that
are generated online by src/01_data_collection.py from the official FIFA standings and
bracket page.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from feature_enhancements import numeric_feature_frame
except Exception:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    from feature_enhancements import numeric_feature_frame

LABELS = [0, 1, 2]

ALIASES = {
    "USA": "United States",
    "Turkey": "Turkiye",
    "Türkiye": "Turkiye",
    "Curacao": "Curacao",
    "Curaçao": "Curacao",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Ivory Coast": "Cote d'Ivoire",
    "South Korea": "Korea Republic",
    "Bosnia": "Bosnia and Herzegovina",
    "DR Congo": "Congo DR",
}


def clean(x: object) -> str:
    return ALIASES.get(str(x).strip(), str(x).strip())


class TournamentSimulator:
    def __init__(
        self,
        model: str = "models/ensemble_model.pkl",
        team_features: str = "data/processed/team_features_current.csv",
        groups: str = "data/config/worldcup_2026_groups.csv",
        r32: str = "data/config/worldcup_2026_r32_slots.csv",
        edges: str = "data/config/worldcup_2026_knockout_edges.csv",
        seed: int = 42,
    ):
        self.rng = np.random.default_rng(seed)
        bundle = joblib.load(model)
        self.model = bundle["model"]
        self.features = list(bundle["feature_names"])
        self.classes = [int(c) for c in bundle.get("class_labels", LABELS)]

        team = pd.read_csv(team_features)
        team["team"] = team["team"].map(clean)
        self.team = team.drop_duplicates("team", keep="last").set_index("team")

        self.groups = self.load_groups(groups)
        self.r32 = self.load_r32(r32)
        self.edges = self.load_edges(edges)
        self.missing = Counter()
        self.prob_cache: dict[tuple[str, str], dict[int, float]] = {}
        self.all_teams = sorted({team for teams in self.groups.values() for team in teams})
        self.precompute_probabilities()

    def load_groups(self, path: str) -> dict[str, list[str]]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Missing online-generated FIFA groups file: {p}. Run python run_pipeline.py first.")
        df = pd.read_csv(p)
        required = {"group", "team"}
        if not required.issubset(df.columns):
            raise ValueError(f"{p} must contain columns {sorted(required)}")
        df["team"] = df["team"].map(clean)
        groups = {g: s["team"].tolist() for g, s in df.groupby("group", sort=True)}
        if len(groups) != 12 or any(len(v) != 4 for v in groups.values()):
            raise ValueError(f"{p} must contain 12 groups of four teams.")
        return groups

    def load_r32(self, path: str) -> pd.DataFrame:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Missing online-generated Round-of-32 file: {p}. Run python run_pipeline.py first.")
        df = pd.read_csv(p)
        required = {"match_id", "slot_1", "slot_2"}
        if not required.issubset(df.columns):
            raise ValueError(f"{p} must contain columns {sorted(required)}")
        if len(df) != 16:
            raise ValueError(f"{p} must contain 16 Round-of-32 matches.")
        return df

    def load_edges(self, path: str) -> pd.DataFrame:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Missing online-generated knockout edge file: {p}. Run python run_pipeline.py first.")
        df = pd.read_csv(p)
        required = {"stage", "match_id", "left_match_id", "right_match_id"}
        if not required.issubset(df.columns):
            raise ValueError(f"{p} must contain columns {sorted(required)}")
        if len(df) != 15:
            raise ValueError(f"{p} must contain 15 knockout match edges from Round of 16 to final.")
        return df

    def value(self, team: str, col: str, default: float = np.nan) -> float:
        team = clean(team)
        if team not in self.team.index or col not in self.team.columns:
            return default
        v = self.team.loc[team, col]
        v = v.iloc[-1] if isinstance(v, pd.Series) else v
        try:
            return float(v)
        except Exception:
            return default

    def make_features(self, home: str, away: str) -> pd.DataFrame:
        home = clean(home)
        away = clean(away)
        base = {
            "home_elo_pre": self.value(home, "elo", 1500),
            "away_elo_pre": self.value(away, "elo", 1500),
            "elo_diff": self.value(home, "elo", 1500) - self.value(away, "elo", 1500),
            "elo_expected_home": 1.0 / (1.0 + 10.0 ** ((self.value(away, "elo", 1500) - self.value(home, "elo", 1500)) / 400.0)),
            "both_have_pis_snapshot": 1.0 if home in self.team.index and away in self.team.index else 0.0,
        }
        candidate_bases = sorted(set([
            "avg_pis", "median_pis", "max_pis", "top5_pis", "squad_value",
            "avg_pass_accuracy", "pressing_intensity", "interceptions_p90", "key_passes_p90",
            "goals_p90", "national_minutes", "national_goals_p90", "national_assists_p90",
            "form_points_5", "form_win_rate_5", "form_goals_for_5", "form_goals_against_5",
            "form_goal_diff_5", "available_players", "availability_rate", "top11_available_pis",
            "squad_depth_pis", "avg_age", "u23_count", "over30_count", "experience_index",
            "fw_pis", "mf_pis", "df_pis", "gk_pis", "position_balance", "fifa_rank", "fifa_points"
        ] + [c[5:] for c in self.features if c.startswith("home_")] + [c[5:] for c in self.features if c.startswith("away_")] + [c[5:] for c in self.features if c.startswith("diff_")]))
        for b in candidate_bases:
            hv = self.value(home, b, np.nan)
            av = self.value(away, b, np.nan)
            base[f"home_{b}"] = hv
            base[f"away_{b}"] = av
            base[f"diff_{b}"] = hv - av
        raw = pd.DataFrame([base])
        X = numeric_feature_frame(raw, self.features)
        for f in self.features:
            if f not in X.columns or pd.isna(X.iloc[0][f]):
                self.missing[f] += 1
        return X.fillna(0.0)

    def _normalise_probability_row(self, row: np.ndarray, classes: list[int]) -> dict[int, float]:
        out = {0: 0.0, 1: 0.0, 2: 0.0}
        for i, c in enumerate(classes):
            if int(c) in out:
                out[int(c)] = float(row[i])
        s = sum(out.values())
        return {k: (v / s if s else 1 / 3) for k, v in out.items()}

    def precompute_probabilities(self) -> None:
        rows = []
        keys = []
        for h in self.all_teams:
            for a in self.all_teams:
                if h == a:
                    continue
                keys.append((h, a))
                rows.append(self.make_features(h, a).iloc[0].to_dict())
        if not rows:
            return
        X = pd.DataFrame(rows, columns=self.features)
        proba = self.model.predict_proba(X)
        classes = list(getattr(self.model, "classes_", self.classes))
        for key, row in zip(keys, proba):
            self.prob_cache[key] = self._normalise_probability_row(row, classes)

    def probs(self, home: str, away: str) -> dict[int, float]:
        key = (clean(home), clean(away))
        if key in self.prob_cache:
            return self.prob_cache[key]
        p = self.model.predict_proba(self.make_features(home, away))[0]
        classes = list(getattr(self.model, "classes_", self.classes))
        return self._normalise_probability_row(p, classes)

    def sample_score(self, outcome: int, p: dict[int, float]) -> tuple[int, int]:
        margin = p[2] - p[0]
        lh = float(np.exp(np.log(1.35) + 0.55 * margin))
        la = float(np.exp(np.log(1.10) - 0.55 * margin))
        for _ in range(80):
            hg = int(self.rng.poisson(lh))
            ag = int(self.rng.poisson(la))
            if (outcome == 2 and hg > ag) or (outcome == 1 and hg == ag) or (outcome == 0 and ag > hg):
                return hg, ag
        return (1, 0) if outcome == 2 else (0, 1) if outcome == 0 else (1, 1)

    def match90(self, home: str, away: str) -> tuple[int, int, dict[int, float]]:
        p = self.probs(home, away)
        outcome = int(self.rng.choice(LABELS, p=[p[0], p[1], p[2]]))
        hg, ag = self.sample_score(outcome, p)
        return hg, ag, p

    def group_stage(self) -> pd.DataFrame:
        rows = []
        for g, teams in self.groups.items():
            table = {
                t: {
                    "group": g,
                    "team": t,
                    "points": 0,
                    "gf": 0,
                    "ga": 0,
                    "gd": 0,
                    "strength": self.value(t, "avg_pis", 0) + self.value(t, "elo", 1500) / 1000,
                }
                for t in teams
            }
            for h, a in combinations(teams, 2):
                hg, ag, _ = self.match90(h, a)
                table[h]["gf"] += hg
                table[h]["ga"] += ag
                table[a]["gf"] += ag
                table[a]["ga"] += hg
                if hg > ag:
                    table[h]["points"] += 3
                elif ag > hg:
                    table[a]["points"] += 3
                else:
                    table[h]["points"] += 1
                    table[a]["points"] += 1
            ranked = sorted(
                table.values(),
                key=lambda r: (r["points"], r["gf"] - r["ga"], r["gf"], r["strength"], self.rng.random()),
                reverse=True,
            )
            for i, r in enumerate(ranked, 1):
                r["gd"] = r["gf"] - r["ga"]
                r["rank"] = i
                rows.append(r)
        return pd.DataFrame(rows)

    def resolve(self, slot: str, standings: pd.DataFrame, thirds: pd.DataFrame, used: set[str]) -> str:
        kind, val = slot.split(":", 1)
        if kind == "winner":
            return str(standings[(standings["group"] == val) & (standings["rank"] == 1)].iloc[0]["team"])
        if kind == "runner_up":
            return str(standings[(standings["group"] == val) & (standings["rank"] == 2)].iloc[0]["team"])
        candidates = val.split("/")
        avail = thirds[(thirds["group"].isin(candidates)) & (~thirds["group"].isin(used))]
        if avail.empty:
            avail = thirds[~thirds["group"].isin(used)]
        chosen = avail.sort_values(["points", "gd", "gf", "strength"], ascending=False).iloc[0]
        used.add(str(chosen["group"]))
        return str(chosen["team"])

    def knockout_match(self, a: str, b: str) -> str:
        p = self.probs(a, b)
        pa = p[2] + 0.5 * p[1]
        return a if self.rng.random() < pa else b

    def knockout(self, standings: pd.DataFrame, thirds: pd.DataFrame) -> tuple[str, dict[int, str]]:
        winners: dict[int, str] = {}
        used: set[str] = set()
        for _, m in self.r32.sort_values("match_id").iterrows():
            a = self.resolve(str(m.slot_1), standings, thirds, used)
            b = self.resolve(str(m.slot_2), standings, thirds, used)
            winners[int(m.match_id)] = self.knockout_match(a, b)
        stage_order = ["round_of_16", "quarter_final", "semi_final", "final"]
        for stage in stage_order:
            rows = self.edges[self.edges["stage"] == stage].sort_values("match_id")
            for _, m in rows.iterrows():
                left = winners[int(m.left_match_id)]
                right = winners[int(m.right_match_id)]
                winners[int(m.match_id)] = self.knockout_match(left, right)
        return winners[104], winners

    def run_once(self) -> tuple[str, dict[int, str], set[str]]:
        standings = self.group_stage()
        thirds = standings[standings["rank"] == 3].sort_values(["points", "gd", "gf", "strength"], ascending=False).head(8)
        champion, winners = self.knockout(standings, thirds)
        qualifiers = set(standings.loc[standings["rank"] <= 2, "team"]).union(set(thirds["team"]))
        return champion, winners, qualifiers

    def run(self, n: int) -> dict[str, object]:
        counts = {k: Counter() for k in ["round_of_32", "round_of_16", "quarter_final", "semi_final", "final", "champion"]}
        for _ in range(n):
            champion, winners, qualifiers = self.run_once()
            counts["champion"][champion] += 1
            for t in qualifiers:
                counts["round_of_32"][t] += 1
            for mid in range(73, 89):
                counts["round_of_16"][winners[mid]] += 1
            for mid in range(89, 97):
                counts["quarter_final"][winners[mid]] += 1
            for mid in range(97, 101):
                counts["semi_final"][winners[mid]] += 1
            for mid in [101, 102]:
                counts["final"][winners[mid]] += 1
        return {
            "n_simulations": n,
            "probabilities": {
                k: dict(sorted({t: c / n for t, c in v.items()}.items(), key=lambda x: x[1], reverse=True))
                for k, v in counts.items()
            },
            "missing_feature_counts": dict(self.missing),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    Path("output").mkdir(exist_ok=True)
    res = TournamentSimulator(seed=args.seed).run(args.n)
    Path("output/worldcup_2026_simulation_baseline.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(res["probabilities"]["champion"].items(), columns=["team", "champion_probability"]).to_csv(
        "output/worldcup_2026_champion_probabilities_baseline.csv", index=False
    )
    summary = []
    for stage, probs in res.get("probabilities", {}).items():
        for team, probability in probs.items():
            summary.append({"stage": stage, "team": team, "probability": probability})
    if summary:
        pd.DataFrame(summary).to_csv("output/simulation_summary.csv", index=False)
    print(json.dumps(res["probabilities"]["champion"], indent=2))


if __name__ == "__main__":
    main()
