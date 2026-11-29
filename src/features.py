"""Phase 3: build the model feature table in DuckDB, verify it, and profile it.

The feature logic lives in sql/features.sql (one CREATE TABLE statement).
This script runs it, then checks the result three ways before trusting it:

  1. Row counts: one feature row per TRANSFER/CASH_OUT transaction, with the
     same fraud count the EDA found.
  2. Invariants: e.g. "no receiver history" rows have NULL history stats.
  3. Brute force: for 2,000 real transactions (1,000 fraud, 1,000 legit), the
     history features are recomputed with a plain join + filter on
     `step < current step` and must match exactly. This guards the
     strictly-earlier-steps rule on the real data, not just on test fixtures.

Outputs:
    table `features` in data/processed/paysim.duckdb
    reports/feature_profile.md

Run from the project root:
    python -m src.features
"""
from pathlib import Path

import duckdb
import pandas as pd

from src.reporting import Report

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "paysim.duckdb"
SQL_PATH = ROOT / "sql" / "features.sql"
REPORT_PATH = ROOT / "reports" / "feature_profile.md"

# ----------------------------------------------------------------------------
# Feature sets. Phase 5 imports these; nothing else decides model inputs.
# ----------------------------------------------------------------------------
FEATURE_SET_A = [
    "is_transfer",
    "amount",
    "log_amount",
    "dest_seen_before",
    "dest_prior_txn_count",
    "dest_prior_amount_mean",
    "dest_prior_amount_max",
    "amount_to_dest_prior_mean",
]
# Ablation: receiver recency. On low-volume days these shift sharply for
# legit transactions too (section 6 of the profile), so they partly encode
# "quiet period" (when fraud share is high) rather than the receiver.
RECENCY_COLUMNS = ["dest_txn_count_prev_24_steps", "dest_steps_since_last"]
# Ablation 1: the balance columns the dataset notes say must not be used
# (Phase 2, section 6). Added back only to measure how much they inflate scores.
BALANCE_COLUMNS = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
# Ablation 2: hour of day, whose signal is mostly the simulator's flat fraud
# rate against a daily legit cycle (Phase 2, section 4).
HOUR_COLUMNS = ["hour_of_day"]

FEATURE_SETS = {
    "A": FEATURE_SET_A,
    "A+recency": FEATURE_SET_A + RECENCY_COLUMNS,
    "A+balances": FEATURE_SET_A + BALANCE_COLUMNS,
    "A+hour": FEATURE_SET_A + HOUR_COLUMNS,
}

DEFINITIONS = {
    "is_transfer": "1 if type = TRANSFER, 0 if CASH_OUT",
    "amount": "transaction amount",
    "log_amount": "ln(1 + amount)",
    "dest_seen_before": "1 if the receiver received anything in an earlier step",
    "dest_prior_txn_count": "transactions the receiver received in all earlier steps",
    "dest_txn_count_prev_24_steps": "transactions the receiver received in steps [step-24, step-1]",
    "dest_steps_since_last": "steps since the receiver last received (NULL if never)",
    "dest_prior_amount_mean": "mean amount the receiver received in earlier steps (NULL if never)",
    "dest_prior_amount_max": "max amount the receiver received in earlier steps (NULL if never)",
    "amount_to_dest_prior_mean": "amount / dest_prior_amount_mean (NULL if never)",
    "oldbalanceOrg": "sender balance before (raw column)",
    "newbalanceOrig": "sender balance after (raw column)",
    "oldbalanceDest": "receiver balance before (raw column)",
    "newbalanceDest": "receiver balance after (raw column)",
    "hour_of_day": "(step - 1) % 24",
}
# Binary columns are summarised by their mean (share of 1s), not a median.
BINARY = {"is_transfer", "dest_seen_before"}

# Days whose legit volume (all types) is below this are "low-volume" days.
# Phase 2 showed a wide gap between the two groups; the profile prints the
# gap so the threshold choice can be checked.
LOW_VOLUME_LEGIT_PER_DAY = 100_000

BRUTE_FORCE_SAMPLE_PER_CLASS = 1_000


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.sql(sql).df()


def set_label(col: str) -> str:
    if col in FEATURE_SET_A:
        return "A"
    if col in RECENCY_COLUMNS:
        return "ablation: recency"
    if col in BALANCE_COLUMNS:
        return "ablation: balances"
    return "ablation: hour"


# ----------------------------------------------------------------------------
# Build and verify
# ----------------------------------------------------------------------------
def build_features(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(SQL_PATH.read_text(encoding="utf-8"))


def verify_counts(con, rpt: Report) -> None:
    rpt.h2("1. Row counts")
    df = q(con, """
        SELECT 'transactions (TRANSFER + CASH_OUT)' AS source,
               count(*) AS rows, sum(isFraud)::BIGINT AS fraud,
               count(DISTINCT txn_id) AS distinct_txn_id
        FROM transactions WHERE type IN ('TRANSFER', 'CASH_OUT')
        UNION ALL
        SELECT 'features', count(*), sum(isFraud)::BIGINT, count(DISTINCT txn_id)
        FROM features
    """)
    rpt.table(df)
    src, feat = df.iloc[0], df.iloc[1]
    assert feat["rows"] == src["rows"] == feat["distinct_txn_id"], "row count mismatch"
    assert feat["fraud"] == src["fraud"], "fraud count mismatch"
    rpt.bullets([f"One feature row per TRANSFER/CASH_OUT transaction "
                 f"({int(feat['rows']):,} rows, {int(feat['fraud']):,} fraud). Check passed."])


def verify_invariants(con, rpt: Report) -> None:
    rpt.h2("2. Invariants")
    checks = {
        "no history <=> NULL steps-since-last":
            "(dest_seen_before = 0) <> (dest_steps_since_last IS NULL)",
        "no history <=> NULL prior mean":
            "(dest_seen_before = 0) <> (dest_prior_amount_mean IS NULL)",
        "prev-24 count <= all-earlier count":
            "dest_txn_count_prev_24_steps > dest_prior_txn_count",
        "steps since last >= 1 (same step never counts)":
            "dest_steps_since_last < 1",
        "prior max >= prior mean":
            "dest_prior_amount_max < dest_prior_amount_mean - 1e-6",
        "always-defined columns with NULLs":
            " OR ".join(f"{c} IS NULL" for c in
                        ["is_transfer", "amount", "log_amount", "dest_seen_before",
                         "dest_prior_txn_count", "dest_txn_count_prev_24_steps"]),
    }
    exprs = ",\n".join(f"count(*) FILTER (WHERE {cond}) AS c{i}"
                       for i, cond in enumerate(checks.values()))
    row = q(con, f"SELECT {exprs} FROM features").iloc[0]
    df = pd.DataFrame({"check": list(checks), "violations": [int(v) for v in row]})
    rpt.table(df)
    assert (df.violations == 0).all(), "invariant violated"
    rpt.bullets(["All invariants hold."])


def verify_brute_force(con, rpt: Report, n: int = BRUTE_FORCE_SAMPLE_PER_CLASS) -> None:
    rpt.h2("3. Brute-force check of the history features")
    rpt.text(f"For {n:,} fraud and {n:,} legit transactions (picked by "
             "`ORDER BY hash(txn_id)`, so the sample is fixed across runs), each "
             "history feature is recomputed directly from `transactions` with "
             "`o.step < g.step` and compared with the window-function result.")
    df = q(con, f"""
        WITH sample AS (
            SELECT txn_id FROM (SELECT txn_id FROM features WHERE isFraud = 1
                                ORDER BY hash(txn_id) LIMIT {n})
            UNION ALL
            SELECT txn_id FROM (SELECT txn_id FROM features WHERE isFraud = 0
                                ORDER BY hash(txn_id) LIMIT {n})
        ),
        targets AS (
            SELECT t.txn_id, t.nameDest, t.step
            FROM transactions AS t SEMI JOIN sample USING (txn_id)
        ),
        brute AS (
            SELECT g.txn_id,
                   count(o.txn_id) FILTER (WHERE o.step < g.step)              AS prior_count,
                   count(o.txn_id) FILTER (WHERE o.step BETWEEN g.step - 24
                                                       AND g.step - 1)        AS prev_24,
                   g.step - max(o.step) FILTER (WHERE o.step < g.step)        AS since_last,
                   max(o.amount) FILTER (WHERE o.step < g.step)               AS prior_max,
                   avg(o.amount) FILTER (WHERE o.step < g.step)               AS prior_mean
            FROM targets AS g
            LEFT JOIN transactions AS o ON o.nameDest = g.nameDest
            GROUP BY g.txn_id, g.step
        )
        SELECT count(*) AS checked,
               count(*) FILTER (WHERE b.prior_count > 0) AS checked_with_history,
               count(*) FILTER (WHERE f.dest_prior_txn_count IS DISTINCT FROM b.prior_count)
                   AS bad_prior_count,
               count(*) FILTER (WHERE f.dest_txn_count_prev_24_steps IS DISTINCT FROM b.prev_24)
                   AS bad_prev_24,
               count(*) FILTER (WHERE f.dest_steps_since_last IS DISTINCT FROM b.since_last)
                   AS bad_since_last,
               count(*) FILTER (WHERE f.dest_prior_amount_max IS DISTINCT FROM b.prior_max)
                   AS bad_prior_max,
               count(*) FILTER (WHERE CASE
                   WHEN f.dest_prior_amount_mean IS NULL AND b.prior_mean IS NULL THEN false
                   WHEN f.dest_prior_amount_mean IS NULL OR b.prior_mean IS NULL THEN true
                   ELSE abs(f.dest_prior_amount_mean - b.prior_mean)
                        > 1e-9 * greatest(1, abs(b.prior_mean)) END)
                   AS bad_prior_mean
        FROM sample JOIN features AS f USING (txn_id) JOIN brute AS b USING (txn_id)
    """)
    rpt.table(df)
    r = df.iloc[0]
    bad = [c for c in df.columns if c.startswith("bad_") and r[c] != 0]
    assert r["checked"] == 2 * n, "sample size mismatch"
    assert not bad, f"brute-force mismatch in {bad}"
    rpt.bullets([f"All {int(r['checked']):,} rows match "
                 f"({int(r['checked_with_history']):,} of them have receiver history)."])


# ----------------------------------------------------------------------------
# Profile
# ----------------------------------------------------------------------------
def profile_features(con, rpt: Report) -> None:
    rpt.h2("4. Feature definitions")
    rpt.text("Feature set A is the main model's input. Ablation columns are added "
             "back only in the ablation experiments (A+recency, A+balances, "
             "A+hour). `txn_id`, `step`, `day`, "
             "`type` and `isFraud` are keys, split columns and the label, never inputs.")
    cols = FEATURE_SET_A + RECENCY_COLUMNS + BALANCE_COLUMNS + HOUR_COLUMNS
    rpt.table(pd.DataFrame({
        "column": cols,
        "set": [set_label(c) for c in cols],
        "definition": [DEFINITIONS[c] for c in cols],
    }))

    rpt.h2("5. Feature distributions by class")
    rpt.text("Binary columns show the share of 1s as `mean`. Medians and means "
             "ignore NULLs; `null_pct` shows how many rows that leaves out.")
    stats = pd.concat([q(con, f"""
        SELECT '{c}' AS column,
               round(100 * avg(({c} IS NULL)::INTEGER), 2)                AS null_pct,
               round(quantile_cont({c}, 0.5) FILTER (WHERE isFraud = 0), 3) AS median_legit,
               round(quantile_cont({c}, 0.5) FILTER (WHERE isFraud = 1), 3) AS median_fraud,
               round(avg({c}) FILTER (WHERE isFraud = 0), 3)               AS mean_legit,
               round(avg({c}) FILTER (WHERE isFraud = 1), 3)               AS mean_fraud
        FROM features
    """) for c in cols], ignore_index=True)
    rpt.table(stats)


def profile_volume_periods(con, rpt: Report) -> None:
    rpt.h2("6. Do history features shift on low-volume days?")
    rpt.text(
        "Phase 2 found that legit volume collapses on some days while fraud stays "
        "flat. If a receiver-history feature also drops on those days for *legit* "
        "transactions, part of its signal is \"this is a low-volume period\" (when "
        "fraud share is high) rather than anything about the receiver. Days are "
        f"split by legit volume across all types (< {LOW_VOLUME_LEGIT_PER_DAY:,} = low)."
    )
    days = q(con, f"""
        SELECT (step - 1) // 24 + 1 AS day,
               count(*) FILTER (WHERE isFraud = 0) AS legit_all_types
        FROM transactions GROUP BY day ORDER BY day
    """)
    low = days[days.legit_all_types < LOW_VOLUME_LEGIT_PER_DAY]
    normal = days[days.legit_all_types >= LOW_VOLUME_LEGIT_PER_DAY]
    rpt.bullets([
        f"Low-volume days ({len(low)}): {', '.join(str(d) for d in low.day)}.",
        f"Gap: busiest low-volume day has {low.legit_all_types.max():,} legit "
        f"transactions; quietest normal day has {normal.legit_all_types.min():,}.",
    ])
    low_days_sql = ", ".join(str(d) for d in low.day)
    period_sql = f"CASE WHEN day IN ({low_days_sql}) THEN 'low' ELSE 'normal' END"

    counts = q(con, f"""
        SELECT {period_sql} AS period,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud,
               round(100 * avg(isFraud), 3)        AS fraud_pct
        FROM features GROUP BY period ORDER BY period DESC
    """)
    rpt.text("Feature rows (TRANSFER + CASH_OUT) per period:")
    rpt.table(counts)

    rows = []
    # Set A plus the recency columns: this table is the evidence for keeping
    # recency out of set A, so it must keep showing them.
    for c in FEATURE_SET_A + RECENCY_COLUMNS:
        stat = "avg" if c in BINARY else "quantile_cont"
        arg = f"{c}" if c in BINARY else f"{c}, 0.5"
        r = q(con, f"""
            SELECT round({stat}({arg}) FILTER (WHERE isFraud = 0 AND {period_sql} = 'normal'), 3) AS legit_normal,
                   round({stat}({arg}) FILTER (WHERE isFraud = 0 AND {period_sql} = 'low'), 3)    AS legit_low,
                   round({stat}({arg}) FILTER (WHERE isFraud = 1 AND {period_sql} = 'normal'), 3) AS fraud_normal,
                   round({stat}({arg}) FILTER (WHERE isFraud = 1 AND {period_sql} = 'low'), 3)    AS fraud_low
            FROM features
        """).iloc[0]
        rows.append({"column": c, "stat": "mean" if c in BINARY else "median", **r.to_dict()})
    rpt.text("Feature summary by class and period:")
    rpt.table(pd.DataFrame(rows))


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found. Run `python -m src.load` first.")
    rpt = Report("PaySim feature table profile", "python -m src.features",
                 "data/processed/paysim.duckdb")
    with duckdb.connect(str(DB_PATH)) as con:
        build_features(con)
        verify_counts(con, rpt)
        verify_invariants(con, rpt)
        verify_brute_force(con, rpt)
        profile_features(con, rpt)
        profile_volume_periods(con, rpt)
    rpt.write(REPORT_PATH)
    print(f"\nWrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
