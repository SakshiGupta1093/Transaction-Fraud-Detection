"""Model definitions plus saving, loading and scoring, shared by training
(Phase 5), evaluation (Phase 6) and the dashboard (Phase 7), so every phase
scores a transaction exactly the same way.

Each saved model has a `models/<name>.meta.json` holding its kind, input
columns, tree count (XGBoost), primary threshold and all operating points.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

# Logistic regression needs log-scaled inputs. `log_amount` already is, so the
# raw `amount` column (same information) is left out to avoid two collinear
# copies. NULL history stats (receiver never seen) are imputed as 0; the
# `dest_seen_before` flag tells the model which rows that applies to.
LR_LOG1P = ["dest_prior_txn_count", "dest_prior_amount_mean",
            "dest_prior_amount_max", "amount_to_dest_prior_mean"]
LR_PASSTHROUGH = ["is_transfer", "log_amount", "dest_seen_before"]
LR_INPUTS = LR_LOG1P + LR_PASSTHROUGH
LR_PARAMS = {"C": 1.0, "max_iter": 2000}

# Phase 2: fraud TRANSFERs go to new receivers, fraud CASH_OUTs mostly to
# known ones, so "receiver seen before" points in opposite directions by
# type. A linear model needs this product term to express that.
INTERACTION = "transfer_x_dest_seen"


def add_interaction(X: pd.DataFrame) -> pd.DataFrame:
    """Append is_transfer * dest_seen_before (inside the saved pipeline, so
    callers pass only the base columns)."""
    X = X.copy()
    X[INTERACTION] = X["is_transfer"] * X["dest_seen_before"]
    return X


def build_lr(interaction: bool) -> Pipeline:
    zero = SimpleImputer(strategy="constant", fill_value=0.0)
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    raw_cols = LR_PASSTHROUGH + ([INTERACTION] if interaction else [])
    steps = []
    if interaction:
        steps.append(("interaction", FunctionTransformer(add_interaction)))
    steps += [
        ("pre", ColumnTransformer([
            ("log1p", Pipeline([("impute", zero), ("log1p", log1p)]), LR_LOG1P),
            ("raw", SimpleImputer(strategy="constant", fill_value=0.0), raw_cols),
        ])),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(**LR_PARAMS)),
    ]
    return Pipeline(steps)


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """The no-learning baseline: 1 for a TRANSFER to a never-seen receiver."""
    return ((df.is_transfer == 1) & (df.dest_seen_before == 0)).astype(float).to_numpy()


def to_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    # Nullable integer columns (NULL = no history) become float NaN, which
    # XGBoost treats as missing and the LR imputer fills.
    return df[cols].astype("float64")


def file_stem(name: str) -> str:
    return name.replace("+", "_plus_")


def save(name: str, model, meta: dict) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    stem = file_stem(name)
    if meta["kind"] == "xgboost":
        model.save_model(MODELS_DIR / f"{stem}.json")
        meta["model_file"] = f"models/{stem}.json"
    elif meta["kind"] == "logistic_regression":
        joblib.dump(model, MODELS_DIR / f"{stem}.joblib")
        meta["model_file"] = f"models/{stem}.joblib"
    else:
        meta["model_file"] = None  # the rule has nothing to save
    (MODELS_DIR / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2),
                                                  encoding="utf-8")


def load(meta: dict):
    if meta["kind"] == "xgboost":
        model = XGBClassifier()
        model.load_model(ROOT / meta["model_file"])
        return model
    if meta["kind"] == "logistic_regression":
        return joblib.load(ROOT / meta["model_file"])
    return None


def load_all() -> list[tuple[dict, object]]:
    """Every saved model as (meta, model), in training order."""
    metas = [json.loads(p.read_text(encoding="utf-8"))
             for p in MODELS_DIR.glob("*.meta.json")]
    metas.sort(key=lambda m: m["order"])
    return [(m, load(m)) for m in metas]


def score(meta: dict, model, df: pd.DataFrame) -> np.ndarray:
    """Fraud score in [0, 1] for each row of df."""
    if meta["kind"] == "rule":
        return rule_score(df)
    X = to_matrix(df, meta["features"])
    if meta["kind"] == "xgboost":
        return model.predict_proba(X, iteration_range=(0, meta["best_iteration"] + 1))[:, 1]
    return model.predict_proba(X)[:, 1]
