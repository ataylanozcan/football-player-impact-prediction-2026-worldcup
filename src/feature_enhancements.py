"""Shared feature-enhancement utilities used by training and simulation.

The functions in this module are deliberately deterministic and leakage-safe. They
only transform pre-match features that already exist in the row. They do not read
post-match statistics or final score columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DROP_COLUMNS = {
    "match_id", "date", "home_team", "away_team", "home_goals", "away_goals",
    "target", "tournament", "neutral"
}

DIFF_BASES = [
    "avg_pis", "median_pis", "max_pis", "top5_pis", "squad_value",
    "avg_pass_accuracy", "pressing_intensity", "interceptions_p90",
    "key_passes_p90", "goals_p90", "national_minutes",
    "national_goals_p90", "national_assists_p90", "form_points_5",
    "form_win_rate_5", "form_goals_for_5", "form_goals_against_5",
    "form_goal_diff_5", "available_players", "availability_rate",
    "avg_age", "u23_count", "over30_count", "experience_index",
    "squad_depth_pis", "top11_available_pis", "fw_pis", "mf_pis", "df_pis",
    "gk_pis", "fifa_rank", "fifa_points"
]

RATIO_BASES = [
    "avg_pis", "top5_pis", "squad_value", "national_minutes", "available_players",
    "experience_index", "squad_depth_pis", "fifa_points"
]


def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def add_probability_proxies(df: pd.DataFrame) -> pd.DataFrame:
    """Add pre-match probability proxies from ELO and optional odds columns.

    If actual odds columns exist, the function uses them. Otherwise it creates a
    market-style proxy from ELO difference. This keeps the pipeline online and
    reproducible even when no open historical international odds source is available.
    """
    out = df.copy()
    elo = _col(out, "elo_diff", 0.0)
    p_home = 1.0 / (1.0 + 10.0 ** (-elo / 400.0))
    p_draw = 0.30 * np.exp(-np.abs(elo) / 500.0) + 0.08
    p_home_adj = p_home * (1.0 - p_draw)
    p_away_adj = (1.0 - p_home) * (1.0 - p_draw)
    total = p_home_adj + p_draw + p_away_adj
    out["market_proxy_home_prob"] = p_home_adj / total
    out["market_proxy_draw_prob"] = p_draw / total
    out["market_proxy_away_prob"] = p_away_adj / total
    out["market_proxy_favorite_prob"] = np.maximum(out["market_proxy_home_prob"], out["market_proxy_away_prob"])
    out["market_proxy_home_edge"] = out["market_proxy_home_prob"] - out["market_proxy_away_prob"]

    odds_cols = {"home_odds", "draw_odds", "away_odds"}
    if odds_cols.issubset(out.columns):
        inv_home = 1.0 / _col(out, "home_odds", np.nan).replace(0, np.nan)
        inv_draw = 1.0 / _col(out, "draw_odds", np.nan).replace(0, np.nan)
        inv_away = 1.0 / _col(out, "away_odds", np.nan).replace(0, np.nan)
        overround = inv_home + inv_draw + inv_away
        mask = overround.replace(0, np.nan).notna()
        out.loc[mask, "odds_home_prob"] = (inv_home[mask] / overround[mask]).astype(float)
        out.loc[mask, "odds_draw_prob"] = (inv_draw[mask] / overround[mask]).astype(float)
        out.loc[mask, "odds_away_prob"] = (inv_away[mask] / overround[mask]).astype(float)
        out["odds_home_edge"] = _col(out, "odds_home_prob", 0) - _col(out, "odds_away_prob", 0)
        out["odds_favorite_prob"] = np.maximum(_col(out, "odds_home_prob", 0), _col(out, "odds_away_prob", 0))
        out["has_bookmaker_odds"] = mask.astype(int)
    else:
        out["has_bookmaker_odds"] = 0
    return out


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add nonlinear difference, ratio and tactical balance features."""
    out = df.copy()
    elo = _col(out, "elo_diff", 0.0)
    out["abs_elo_diff"] = np.abs(elo)
    out["elo_diff_sq"] = elo ** 2

    for base in DIFF_BASES:
        diff = f"diff_{base}"
        if diff in out.columns:
            x = _col(out, diff, 0.0)
            out[f"abs_{diff}"] = np.abs(x)
            out[f"{diff}_sq"] = x ** 2

    for base in RATIO_BASES:
        h = f"home_{base}"
        a = f"away_{base}"
        if h in out.columns and a in out.columns:
            out[f"{base}_ratio"] = _col(out, h, 0.0) / (_col(out, a, 0.0).abs() + 1e-6)

    if {"diff_goals_p90", "diff_key_passes_p90", "diff_pressing_intensity", "diff_interceptions_p90"}.issubset(out.columns):
        out["attack_defence_balance"] = (
            _col(out, "diff_goals_p90", 0) +
            0.30 * _col(out, "diff_key_passes_p90", 0) +
            0.20 * _col(out, "diff_pressing_intensity", 0) +
            0.10 * _col(out, "diff_interceptions_p90", 0)
        )

    if {"diff_avg_pis", "diff_form_points_5", "elo_diff"}.issubset(out.columns):
        out["team_strength_index"] = (
            0.45 * _col(out, "diff_avg_pis", 0) +
            0.30 * (_col(out, "elo_diff", 0) / 400.0) +
            0.25 * _col(out, "diff_form_points_5", 0)
        )

    if {"market_proxy_draw_prob", "abs_elo_diff", "abs_diff_form_goal_diff_5"}.issubset(out.columns):
        out["draw_risk_index"] = (
            _col(out, "market_proxy_draw_prob", 0) +
            0.15 * np.exp(-_col(out, "abs_elo_diff", 0) / 500.0) +
            0.05 * np.exp(-_col(out, "abs_diff_form_goal_diff_5", 0))
        )
    return out


def enhance_match_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all leakage-safe feature transformations."""
    out = add_probability_proxies(df)
    out = add_interaction_features(out)
    return out.replace([np.inf, -np.inf], np.nan)


def numeric_feature_frame(df: pd.DataFrame, feature_names: list[str] | None = None) -> pd.DataFrame:
    """Return numeric feature frame after enhancement."""
    enhanced = enhance_match_dataframe(df)
    X = enhanced.drop(columns=[c for c in DROP_COLUMNS if c in enhanced], errors="ignore")
    X = X.select_dtypes(include=[np.number]).copy()
    if feature_names is not None:
        for col in feature_names:
            if col not in X.columns:
                X[col] = 0.0
        X = X[feature_names]
    return X
