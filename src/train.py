"""Phase 5: train models on the training split and tune them on validation.

The test split is NOT read here. Phase 6 scores it once, with the models and
thresholds saved by this script.

Models (all fitted on train = days 1-12, tuned on validation = days 13-14):
  rule_new_receiver   one-line rule, no learning: flag a TRANSFER to a
                      receiver never seen before. The bar any model must beat.
  lr_A                logistic regression on feature set A (plain baseline).
  lr_A_interaction    same plus one product term, is_transfer x
                      dest_seen_before (no new data, just a shape a linear
                      model cannot otherwise express).
  xgb_A               XGBoost on feature set A (main model).
  xgb_A+recency       ablations: set A plus one group of columns that
  xgb_A+balances      Phase 2/3 flagged as simulator artifacts or leakage,
  xgb_A+hour          to measure how much each inflates scores.

Tuning: validation has only 488 frauds, so the XGBoost grid is kept to four
combinations (max_depth x scale_pos_weight). The number of trees comes from
early stopping (XGBoost's internal aucpr); grid selection and every reported
PR-AUC use sklearn's average precision.

Thresholds, all chosen on validation and saved for Phase 6:
  alert_budget  PRIMARY: at most 100 alerts per day (analyst workload).
  f1_max        threshold with the best F1.
  recall_50     highest threshold that still catches 50% of fraud.

Outputs (models/ is git-ignored; it is rebuilt from data by this script):
    models/<name>.json | .joblib    fitted model
    models/<name>.meta.json         features, params, thresholds, val metrics
    reports/training_summary.md

Run from the project root:
    python -m src.train
"""
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src import models
from src.features import FEATURE_SETS
from src.metrics import (at_k_metrics, best_f1_threshold, slice_metrics,
                         threshold_for_alert_budget, threshold_for_recall)
from src.reporting import Report
from src.split import SPLIT_DAYS, load_split

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "paysim.duckdb"
REPORT_PATH = ROOT / "reports" / "training_summary.md"
SEED = 42

ALERTS_PER_DAY = 100
RECALL_TARGET = 0.5
POINTS = ["alert_budget", "f1_max", "recall_50"]

XGB_FIXED = {
    "n_estimators": 2000,          # upper bound; early stopping picks the count
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "early_stopping_rounds": 100,
    "random_state": SEED,
    "n_jobs": -1,
}
XGB_GRID = [{"max_depth": d, "scale_pos_weight": w} for d in (3, 6) for w in (1, 10)]


def operating_points(y, s, n_days: int) -> dict[str, float]:
    return {
        "alert_budget": threshold_for_alert_budget(s, ALERTS_PER_DAY * n_days),
        "f1_max": best_f1_threshold(y, s),
        "recall_50": threshold_for_recall(y, s, RECALL_TARGET),
    }


def fit_xgb(train, val, cols, params) -> tuple[XGBClassifier, float, float]:
    """Fit with early stopping, then score validation with sklearn's average
    precision. XGBoost's internal `aucpr` (used only to decide when to stop)
    is computed differently, so it is never reported or used to choose."""
    model = XGBClassifier(**XGB_FIXED, **params)
    t0 = time.perf_counter()
    model.fit(models.to_matrix(train, cols), train.isFraud,
              eval_set=[(models.to_matrix(val, cols), val.isFraud)], verbose=False)
    secs = time.perf_counter() - t0
    s = model.predict_proba(models.to_matrix(val, cols),
                            iteration_range=(0, model.best_iteration + 1))[:, 1]
    return model, float(average_precision_score(val.isFraud, s)), secs


def clear_models_dir() -> None:
    """Remove artifacts from earlier runs so a dropped model cannot linger."""
    if models.MODELS_DIR.exists():
        for p in [*models.MODELS_DIR.glob("*.json"), *models.MODELS_DIR.glob("*.joblib")]:
            p.unlink()


def main() -> None:
    rpt = Report("PaySim model training (train + validation only)", "python -m src.train",
                 "data/processed/paysim.duckdb")
    all_cols = list(dict.fromkeys(c for cols in FEATURE_SETS.values() for c in cols))
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        train = load_split(con, "train", all_cols)
        val = load_split(con, "val", all_cols)
    y_val = val.isFraud
    n_val_days = val.day.nunique()
    clear_models_dir()

    rpt.h2("1. Data")
    rpt.table(pd.DataFrame([
        {"split": s, "days": f"{SPLIT_DAYS[s][0]}-{SPLIT_DAYS[s][1]}", "rows": len(df),
         "fraud": int(df.isFraud.sum()), "fraud_rate_pct": round(100 * df.isFraud.mean(), 3)}
        for s, df in [("train", train), ("val", val)]
    ]))
    rpt.text("The test split (days 15-30) is not loaded in this phase. Validation "
             "is used for early stopping, grid selection and the thresholds, so "
             "validation scores below are optimistic; Phase 6's test scores are "
             "the honest ones.")

    trained: list[tuple[dict, object]] = []  # (meta, model) in report order

    def finish(name, kind, feature_set, features, model, extra=None):
        """Score validation, pick the three thresholds, save model + meta."""
        meta = {"name": name, "order": len(trained), "kind": kind,
                "feature_set": feature_set, "features": features, **(extra or {})}
        s = models.score(meta, model, val)
        if kind == "rule":  # binary score: one operating point serves all three
            pts = {p: 1.0 for p in POINTS}
        else:
            pts = operating_points(y_val, s, n_val_days)
        meta["threshold"] = pts["alert_budget"]  # primary; dashboard default
        meta["threshold_policy"] = (f"at most {ALERTS_PER_DAY} alerts/day on validation "
                                    f"(days {SPLIT_DAYS['val'][0]}-{SPLIT_DAYS['val'][1]})")
        meta["operating_points"] = {p: {"threshold": t, "val": slice_metrics(y_val, s, t)}
                                    for p, t in pts.items()}
        budget = ALERTS_PER_DAY * n_val_days
        n_alerts = meta["operating_points"]["alert_budget"]["val"]["flagged"]
        meta["alert_budget"] = {
            "alerts_per_day": ALERTS_PER_DAY,
            "val_budget": budget,
            "val_alerts_at_threshold": n_alerts,
            "val_utilization": n_alerts / budget,
            "val_at_k": at_k_metrics(y_val, s, budget),  # tie-averaged
        }
        models.save(name, model, meta)
        trained.append((meta, model))

    # --- Rule baseline -------------------------------------------------------
    finish("rule_new_receiver", "rule", None, ["is_transfer", "dest_seen_before"], None,
           {"rule": "flag if is_transfer = 1 and dest_seen_before = 0"})

    # --- Logistic regression: plain and with the interaction term ------------
    for name, interaction in [("lr_A", False), ("lr_A_interaction", True)]:
        t0 = time.perf_counter()
        lr = models.build_lr(interaction)
        lr.fit(models.to_matrix(train, models.LR_INPUTS), train.isFraud)
        extra = {"params": models.LR_PARAMS, "fit_seconds": round(time.perf_counter() - t0, 1)}
        if interaction:
            extra["derived_inputs"] = {models.INTERACTION: "is_transfer * dest_seen_before"}
        finish(name, "logistic_regression", "A", models.LR_INPUTS, lr, extra)

    # --- XGBoost: small grid per feature set ------------------------------------
    grid_rows, importances = [], {}
    for fs_name, cols in FEATURE_SETS.items():
        best = None
        for params in XGB_GRID:
            model, val_ap, secs = fit_xgb(train, val, cols, params)
            grid_rows.append({"feature_set": fs_name, **params,
                              "trees": model.best_iteration + 1,
                              "val_pr_auc": round(val_ap, 4), "fit_seconds": round(secs, 1)})
            print(f"  xgb {fs_name:<11} {params} -> trees {model.best_iteration + 1}, "
                  f"val PR-AUC {val_ap:.4f} ({secs:.0f}s)")
            if best is None or val_ap > best[1]:
                best = (model, val_ap, params, secs)
        model, _, params, secs = best
        finish(f"xgb_{fs_name}", "xgboost", fs_name, cols, model, {
            "params": {**{k: v for k, v in XGB_FIXED.items() if k != "n_jobs"}, **params},
            "best_iteration": int(model.best_iteration),
            "fit_seconds": round(secs, 1),
        })
        gain = model.get_booster().get_score(importance_type="gain")
        total = sum(gain.values())
        importances[fs_name] = {c: 100 * gain.get(c, 0.0) / total for c in cols}

    # --- Report -----------------------------------------------------------------
    base = 100 * y_val.mean()
    rpt.h2("2. Validation ranking quality (threshold-free)")
    rpt.text(f"Validation = days 13-14, all normal-volume days, fraud rate {base:.3f}%. "
             "PR-AUC is average precision; lift = PR-AUC / fraud rate. A binary "
             "score (the rule) has a single operating point, so its PR-AUC is low "
             "by construction.")
    rpt.table(pd.DataFrame([{
        "model": m["name"], "feature_set": m["feature_set"] or "-",
        "val_pr_auc": round(m["operating_points"]["f1_max"]["val"]["pr_auc"], 4),
        "val_pr_auc_lift": round(m["operating_points"]["f1_max"]["val"]["pr_auc_lift"], 1),
        "val_roc_auc": round(m["operating_points"]["f1_max"]["val"]["roc_auc"], 4),
    } for m, _ in trained]))

    rpt.h2("3. Operating points on validation")
    rpt.text(f"`alert_budget` (primary): at most {ALERTS_PER_DAY} alerts/day, i.e. "
             f"{ALERTS_PER_DAY * n_val_days} over the {n_val_days} validation days. "
             f"`f1_max`: best F1. `recall_50`: highest threshold with recall >= "
             f"{RECALL_TARGET:.0%}. The rule has one operating point, shown once.")
    rows = []
    for m, _ in trained:
        for p in (POINTS[:1] if m["kind"] == "rule" else POINTS):
            v = m["operating_points"][p]["val"]
            rows.append({"model": m["name"],
                         "point": "single point" if m["kind"] == "rule" else p,
                         "threshold": round(m["operating_points"][p]["threshold"], 4),
                         "alerts": v["flagged"],
                         "alerts_per_day": round(v["flagged"] / n_val_days, 1),
                         "precision": round(v["precision"], 3),
                         "recall": round(v["recall"], 3),
                         "f1": round(v["f1"], 3)})
    rpt.table(pd.DataFrame(rows))

    rpt.h2("4. Alert budget: utilisation and tie-aware precision@k")
    budget = ALERTS_PER_DAY * n_val_days
    rpt.text(
        f"Budget = {ALERTS_PER_DAY} alerts/day x {n_val_days} days = {budget} on validation. "
        "The primary threshold is a hard cap: rows tied at the boundary are all "
        "flagged or all left out, so a model whose scores have a large tied block "
        "just below the cap uses less than its budget (`utilisation` = alerts / budget). "
        "`precision_at_k` / `recall_at_k` (k = budget) instead fill the budget "
        "exactly and average over ties: rows above the k-th score count in full, "
        "and the block tied with the k-th score fills the remaining slots at its "
        "own fraud rate (the expected result of random tie-breaking). "
        "`tied_block` is the size of that block. The rule's score is binary, so it "
        "cannot be capped: its threshold flags every rule hit."
    )
    rpt.table(pd.DataFrame([{
        "model": m["name"],
        "alerts_at_threshold": m["alert_budget"]["val_alerts_at_threshold"],
        "utilisation_pct": round(100 * m["alert_budget"]["val_utilization"], 1),
        "precision_at_threshold": round(m["operating_points"]["alert_budget"]["val"]["precision"], 3),
        "precision_at_k": round(m["alert_budget"]["val_at_k"]["precision_at_k"], 3),
        "recall_at_k": round(m["alert_budget"]["val_at_k"]["recall_at_k"], 3),
        "tied_block": m["alert_budget"]["val_at_k"]["tied_block_at_cutoff"],
    } for m, _ in trained]))

    rpt.h2("5. XGBoost grid (validation PR-AUC at the early-stopped tree count)")
    rpt.text("Fixed: " + ", ".join(f"{k}={v}" for k, v in XGB_FIXED.items()
                                   if k not in ("n_jobs", "random_state")) +
             f", random_state={SEED}. `trees` is the early-stopped count (stopping "
             "uses XGBoost's internal aucpr); `val_pr_auc` is sklearn's average "
             "precision, the same metric as everywhere else. The best row per "
             "feature set is kept.")
    rpt.table(pd.DataFrame(grid_rows))

    rpt.h2("6. Logistic regression coefficients")
    rpt.text("Inputs are log1p-transformed where named `log1p__`, then standardised, "
             "so coefficient size is comparable across inputs within a model.")
    for m, lr in trained:
        if m["kind"] != "logistic_regression":
            continue
        rpt.text(f"**{m['name']}**")
        rpt.table(pd.DataFrame({
            "input": lr.named_steps["pre"].get_feature_names_out(),
            "coefficient": np.round(lr.named_steps["lr"].coef_[0], 3),
        }).sort_values("coefficient", key=abs, ascending=False))

    rpt.h2("7. XGBoost feature importance (share of total gain, %)")
    imp = pd.DataFrame(importances).round(1)
    imp.insert(0, "column", imp.index)
    rpt.table(imp)

    rpt.write(REPORT_PATH)
    print(f"\nWrote {REPORT_PATH.relative_to(ROOT)} and models to models/")


if __name__ == "__main__":
    main()
