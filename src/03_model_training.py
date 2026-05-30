"""Train leakage-safe match-outcome models from engineered features.

The target is read from data/processed/match_features.csv and is created from real
pre-match rows only. This module adds the enhanced feature layer described in the
thesis: probability proxies, nonlinear differences, ratios, calibrated probability
metrics, a draw-focused model and time-series validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

try:
    from feature_enhancements import enhance_match_dataframe, numeric_feature_frame
except Exception:  # pragma: no cover, allows running from different working dirs
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    from feature_enhancements import enhance_match_dataframe, numeric_feature_frame

LABELS = [0, 1, 2]
NAMES = {0: "away_win", 1: "draw", 2: "home_win"}


class TwoStageOutcomeModel(BaseEstimator, ClassifierMixin):
    """Draw-focused model.

    Stage 1 estimates draw versus not-draw. Stage 2 estimates home versus away for
    non-draw matches. The final probability vector is [away, draw, home].
    """

    def __init__(self, draw_estimator: Any = None, side_estimator: Any = None):
        self.draw_estimator = draw_estimator
        self.side_estimator = side_estimator

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        if self.draw_estimator is None:
            self.draw_estimator_ = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, class_weight="balanced", random_state=42)
        else:
            self.draw_estimator_ = clone(self.draw_estimator)
        if self.side_estimator is None:
            self.side_estimator_ = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, class_weight="balanced", random_state=43)
        else:
            self.side_estimator_ = clone(self.side_estimator)
        self.draw_estimator_.fit(X, (y == 1).astype(int))
        mask = y != 1
        if mask.sum() < 2 or len(np.unique(y[mask])) < 2:
            self.side_estimator_ = DummyClassifier(strategy="most_frequent")
            self.side_estimator_.fit(X, (y == 2).astype(int))
        else:
            self.side_estimator_.fit(X[mask], (y[mask] == 2).astype(int))
        self.classes_ = np.array(LABELS)
        return self

    def predict_proba(self, X):
        draw_proba = self.draw_estimator_.predict_proba(X)
        draw_classes = list(getattr(self.draw_estimator_, "classes_", [0, 1]))
        p_draw = draw_proba[:, draw_classes.index(1)] if 1 in draw_classes else np.zeros(X.shape[0])
        side_proba = self.side_estimator_.predict_proba(X)
        side_classes = list(getattr(self.side_estimator_, "classes_", [0, 1]))
        p_home_side = side_proba[:, side_classes.index(1)] if 1 in side_classes else np.zeros(X.shape[0])
        p_away_side = 1.0 - p_home_side
        p_away = (1.0 - p_draw) * p_away_side
        p_home = (1.0 - p_draw) * p_home_side
        out = np.vstack([p_away, p_draw, p_home]).T
        total = out.sum(axis=1)
        out[total == 0] = 1.0 / 3.0
        out[total != 0] = out[total != 0] / total[total != 0][:, None]
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


class WorldCupPredictor:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_names: list[str] = []
        self.model = None
        self.metrics: dict[str, Any] = {}

    def load(self, path: str = "data/processed/match_features.csv") -> pd.DataFrame:
        df = pd.read_csv(path)
        if "target" not in df.columns:
            raise ValueError("match_features.csv must contain target")
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.sort_values("date")
        df = df.dropna(subset=["target"]).copy()
        df["target"] = df["target"].astype(int)
        if df["target"].nunique() < 2:
            raise ValueError("Need at least two outcome classes to train")
        return df.reset_index(drop=True)

    def xy(self, df: pd.DataFrame):
        X = numeric_feature_frame(df, self.feature_names if self.feature_names else None)
        y = df["target"].astype(int)
        if not self.feature_names:
            self.feature_names = X.columns.tolist()
        X = X[self.feature_names]
        return X, y

    def split(self, df: pd.DataFrame, test_size: float = 0.2):
        split = max(1, int(len(df) * (1 - test_size)))
        split = min(split, len(df) - 1)
        return df.iloc[:split].copy(), df.iloc[split:].copy()

    def preprocess(self):
        return ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    self.feature_names,
                )
            ],
            remainder="drop",
        )

    def xgb(self, n_estimators: int = 120, max_depth: int = 3, learning_rate: float = 0.04):
        if XGBClassifier is None:
            return HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, random_state=self.random_state)
        return XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.90,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            reg_lambda=2.0,
            random_state=self.random_state,
            n_jobs=1,
        )

    def binary_xgb(self, seed: int = 42):
        if XGBClassifier is None:
            return LogisticRegression(max_iter=1200, class_weight="balanced")
        return XGBClassifier(
            n_estimators=160,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.90,
            colsample_bytree=0.85,
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
        )

    def models(self):
        rf = RandomForestClassifier(
            n_estimators=80,
            max_depth=12,
            min_samples_split=6,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=self.random_state,
            n_jobs=1,
        )
        gb = self.xgb()
        log = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, alpha=0.0005, class_weight="balanced", random_state=self.random_state)
        two_stage = TwoStageOutcomeModel(draw_estimator=SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, class_weight="balanced", random_state=self.random_state), side_estimator=SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, class_weight="balanced", random_state=self.random_state + 1))
        return {
            "majority_baseline": Pipeline([("preprocess", self.preprocess()), ("model", DummyClassifier(strategy="most_frequent"))]),
            "logistic_regression": Pipeline([("preprocess", self.preprocess()), ("model", log)]),
            "random_forest": Pipeline([("preprocess", self.preprocess()), ("model", rf)]),
            "xgboost_or_fallback": Pipeline([("preprocess", self.preprocess()), ("model", gb)]),
            "weighted_soft_voting": Pipeline(
                [
                    ("preprocess", self.preprocess()),
                    ("model", VotingClassifier([("rf", rf), ("gb", gb)], voting="soft", weights=[1, 3])),
                ]
            ),
            "two_stage_draw_model": Pipeline([("preprocess", self.preprocess()), ("model", two_stage)]),
        }

    def probability_matrix(self, model, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(model, "predict_proba"):
            pred = model.predict(X)
            return np.eye(3)[pred]
        p = model.predict_proba(X)
        full = np.zeros((len(X), 3))
        classes = list(getattr(model, "classes_", LABELS))
        for i, c in enumerate(classes):
            if int(c) in LABELS:
                full[:, LABELS.index(int(c))] = p[:, i]
        rowsum = full.sum(axis=1)
        mask = rowsum != 0
        full[~mask] = 1.0 / 3.0
        full[mask] = full[mask] / rowsum[mask][:, None]
        return full

    def evaluate(self, model, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        pred = model.predict(X)
        out: dict[str, Any] = {
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
            "classification_report": classification_report(
                y,
                pred,
                labels=LABELS,
                target_names=[NAMES[i] for i in LABELS],
                output_dict=True,
                zero_division=0,
            ),
        }
        p = self.probability_matrix(model, X)
        out["log_loss"] = float(log_loss(y, p, labels=LABELS))
        out["brier_multiclass"] = float(np.mean(np.sum((p - np.eye(3)[np.asarray(y, dtype=int)]) ** 2, axis=1)))
        return out

    def select_model(self, results: dict[str, Any]) -> str:
        candidates = {k: v for k, v in results.get("models", {}).items() if isinstance(v, dict) and "accuracy" in v}
        if not candidates:
            return "weighted_soft_voting"
        return max(candidates, key=lambda k: (candidates[k].get("accuracy", 0), candidates[k].get("macro_f1", 0)))

    def write_proxy_importance(self, fitted_models: dict[str, Any]) -> None:
        """Write a fast feature-importance proxy when full SHAP is not enabled."""
        Path("output").mkdir(exist_ok=True)
        imp = None
        try:
            rf_pipe = fitted_models.get("random_forest")
            model = rf_pipe.named_steps["model"] if rf_pipe is not None else None
            values = getattr(model, "feature_importances_", None)
            if values is not None:
                imp = pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": np.asarray(values, dtype=float)})
        except Exception:
            imp = None
        if imp is None:
            imp = pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": np.zeros(len(self.feature_names))})
        imp = imp.sort_values("mean_abs_shap", ascending=False)
        imp.to_csv("output/shap_feature_importance.csv", index=False)
        try:
            import matplotlib.pyplot as plt
            top = imp.head(15).sort_values("mean_abs_shap")
            ax = top.plot.barh(x="feature", y="mean_abs_shap", legend=False, figsize=(8, 6))
            ax.set_xlabel("Feature importance proxy")
            ax.set_ylabel("")
            ax.set_title("Explainability feature importance")
            plt.tight_layout()
            plt.savefig("output/shap_feature_importance.png", dpi=200)
            plt.close()
        except Exception:
            pass
        Path("output/shap_status.json").write_text(json.dumps({"status": "proxy_feature_importance", "reason": "Full SHAP was not enabled for this run. Re-run training with --enable-shap to compute TreeExplainer values."}, indent=2), encoding="utf-8")

    def explain_shap(self, fitted_models: dict[str, Any], X_sample: pd.DataFrame, max_rows: int = 300) -> None:
        Path("output").mkdir(exist_ok=True)
        status_path = Path("output/shap_status.json")
        try:
            import shap  # type: ignore
        except Exception as exc:
            status_path.write_text(json.dumps({"status": "skipped", "reason": f"shap import failed: {exc}"}, indent=2), encoding="utf-8")
            return
        try:
            rf_pipe = fitted_models.get("random_forest")
            if rf_pipe is None:
                raise RuntimeError("random_forest model is not available")
            X_small = X_sample.head(max_rows).copy()
            preprocess = rf_pipe.named_steps["preprocess"]
            model = rf_pipe.named_steps["model"]
            Xt = preprocess.transform(X_small)
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(Xt)
            if isinstance(values, list):
                arr = np.stack([np.abs(v) for v in values], axis=0).mean(axis=(0, 1))
            else:
                arr_values = np.asarray(values)
                if arr_values.ndim == 3:
                    arr = np.abs(arr_values).mean(axis=(0, 2))
                else:
                    arr = np.abs(arr_values).mean(axis=0)
            imp = pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": arr})
            imp = imp.sort_values("mean_abs_shap", ascending=False)
            imp.to_csv("output/shap_feature_importance.csv", index=False)
            try:
                import matplotlib.pyplot as plt
                top = imp.head(15).sort_values("mean_abs_shap")
                ax = top.plot.barh(x="feature", y="mean_abs_shap", legend=False, figsize=(8, 6))
                ax.set_xlabel("Mean absolute SHAP value")
                ax.set_ylabel("")
                ax.set_title("SHAP feature importance")
                plt.tight_layout()
                plt.savefig("output/shap_feature_importance.png", dpi=200)
                plt.close()
            except Exception:
                pass
            status_path.write_text(json.dumps({"status": "created", "rows_used": int(len(X_small)), "model": "random_forest"}, indent=2), encoding="utf-8")
        except Exception as exc:
            status_path.write_text(json.dumps({"status": "skipped", "reason": str(exc)}, indent=2), encoding="utf-8")

    def train(self, df: pd.DataFrame, test_size: float = 0.2, enable_shap: bool = False) -> dict[str, Any]:
        train, test = self.split(df, test_size)
        Xtr, ytr = self.xy(train)
        Xte, yte = self.xy(test)
        results: dict[str, Any] = {
            "split": {"train_rows": int(len(train)), "test_rows": int(len(test))},
            "feature_count": int(len(self.feature_names)),
            "models": {},
        }
        fitted: dict[str, Any] = {}
        for name, model in self.models().items():
            model.fit(Xtr, ytr)
            fitted[name] = model
            results["models"][name] = self.evaluate(model, Xte, yte)
        selected = self.select_model(results)
        results["selected_model"] = selected
        self.model = fitted[selected]
        self.metrics = results
        pred = test[[c for c in ["date", "home_team", "away_team", "home_goals", "away_goals", "target"] if c in test]].copy()
        pred["prediction"] = self.model.predict(Xte)
        proba = self.probability_matrix(self.model, Xte)
        pred["prob_away_win"] = proba[:, 0]
        pred["prob_draw"] = proba[:, 1]
        pred["prob_home_win"] = proba[:, 2]
        pred.to_csv("output/test_predictions.csv", index=False)
        if enable_shap:
            self.explain_shap(fitted, Xte if len(Xte) else Xtr, max_rows=80)
        else:
            self.write_proxy_importance(fitted)
        return results

    def cross_validate(self, df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
        if len(df) < n_splits + 10:
            return pd.DataFrame()
        X, y = self.xy(df)
        rows = []
        for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), 1):
            if y.iloc[tr].nunique() < 2:
                continue
            m = self.models()["weighted_soft_voting"]
            m.fit(X.iloc[tr], y.iloc[tr])
            ev = self.evaluate(m, X.iloc[te], y.iloc[te])
            rows.append({"fold": fold, **{k: v for k, v in ev.items() if isinstance(v, float)}})
        return pd.DataFrame(rows)

    def save(self):
        Path("models").mkdir(exist_ok=True)
        Path("output").mkdir(exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_names": self.feature_names,
                "class_labels": LABELS,
                "class_names": NAMES,
                "feature_enhancement_version": "v9_enhanced_features",
            },
            "models/ensemble_model.pkl",
        )
        Path("output/model_metrics.json").write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        rows = []
        for model_name, vals in self.metrics.get("models", {}).items():
            row = {"model": model_name}
            for k, v in vals.items():
                if isinstance(v, (int, float)):
                    row[k] = v
            rows.append(row)
        if rows:
            pd.DataFrame(rows).to_csv("output/model_metrics.csv", index=False)
        pd.DataFrame({"feature": self.feature_names}).to_csv("output/feature_list.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-splits", type=int, default=0)
    parser.add_argument("--enable-shap", action="store_true", help="Compute full TreeExplainer SHAP values. Slower on large datasets.")
    args = parser.parse_args(argv)
    Path("output").mkdir(exist_ok=True)
    predictor = WorldCupPredictor()
    df = predictor.load()
    predictor.train(df, args.test_size, enable_shap=args.enable_shap)
    cv = predictor.cross_validate(df, args.cv_splits) if args.cv_splits and args.cv_splits > 1 else pd.DataFrame()
    if not cv.empty:
        cv.to_csv("output/cv_results.csv", index=False)
        predictor.metrics["cross_validation_mean"] = cv.mean(numeric_only=True).to_dict()
    else:
        pd.DataFrame().to_csv("output/cv_results.csv", index=False)
        predictor.metrics["cross_validation_note"] = "Time-series cross-validation was not run in this execution. Use --cv-splits 3 or higher to enable it."
    predictor.save()
    print(json.dumps(predictor.metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
