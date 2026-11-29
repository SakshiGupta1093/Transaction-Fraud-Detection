"""Unit tests for sql/features.sql on a tiny hand-built transactions table.

Every expected value below is worked out by hand from ROWS, so each test
states one rule of the feature design and proves the SQL follows it.
"""
import math

import duckdb
import pandas as pd
import pytest

from src.features import (BALANCE_COLUMNS, FEATURE_SET_A, FEATURE_SETS,
                          HOUR_COLUMNS, RECENCY_COLUMNS, build_features)

# (step, type, amount, nameOrig, nameDest, isFraud), in file order.
# Receiver D1 gets money at steps 1, 1, 2, 2, 3 and 27; D2 once; M1 is a merchant.
ROWS = [
    (1, "CASH_IN", 100.0, "C_a", "D1", 0),
    (1, "TRANSFER", 50.0, "C_b", "D1", 0),
    (2, "CASH_OUT", 30.0, "C_c", "D1", 1),
    (2, "TRANSFER", 20.0, "C_d", "D1", 0),
    (3, "DEBIT", 5.0, "C_e", "D1", 0),
    (4, "PAYMENT", 1.0, "C_h", "M1", 0),
    (5, "TRANSFER", 70.0, "C_g", "D2", 0),
    (27, "TRANSFER", 10.0, "C_f", "D1", 1),
]


def build(rows) -> pd.DataFrame:
    """Load `rows` as `transactions` (txn_id = list position), build the
    features with the real SQL, and index the result by (step, amount),
    which is unique in ROWS."""
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE transactions (
            txn_id BIGINT, step INTEGER, type VARCHAR, amount DOUBLE,
            nameOrig VARCHAR, oldbalanceOrg DOUBLE, newbalanceOrig DOUBLE,
            nameDest VARCHAR, oldbalanceDest DOUBLE, newbalanceDest DOUBLE,
            isFraud INTEGER, isFlaggedFraud INTEGER)
    """)
    con.executemany(
        "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, 0, 0, ?, 0, 0, ?, 0)",
        [(i, step, typ, amt, orig, dest, fraud)
         for i, (step, typ, amt, orig, dest, fraud) in enumerate(rows)],
    )
    build_features(con)
    df = con.sql("SELECT * FROM features").df()
    con.close()
    return df.set_index(["step", "amount"]).sort_index()


@pytest.fixture(scope="module")
def feats() -> pd.DataFrame:
    return build(ROWS)


def test_output_has_only_transfer_and_cash_out(feats):
    assert set(feats.type) == {"TRANSFER", "CASH_OUT"}
    assert len(feats) == 5
    assert feats.loc[(1, 50.0), "is_transfer"] == 1
    assert feats.loc[(2, 30.0), "is_transfer"] == 0


def test_same_step_rows_never_count(feats):
    # The CASH_IN to D1 sits earlier in the file but in the SAME step.
    r = feats.loc[(1, 50.0)]
    assert r.dest_prior_txn_count == 0
    assert r.dest_seen_before == 0
    # Both step-2 rows see only steps < 2 (2 rows), not each other.
    assert feats.loc[(2, 30.0), "dest_prior_txn_count"] == 2
    assert feats.loc[(2, 20.0), "dest_prior_txn_count"] == 2


def test_history_counts_all_transaction_types(feats):
    # Step-1 history of D1 = CASH_IN 100 + TRANSFER 50.
    r = feats.loc[(2, 30.0)]
    assert r.dest_seen_before == 1
    assert r.dest_prior_amount_mean == pytest.approx(75.0)
    assert r.dest_prior_amount_max == pytest.approx(100.0)
    assert r.dest_steps_since_last == 1
    assert r.amount_to_dest_prior_mean == pytest.approx(30.0 / 75.0)


def test_24_step_window_boundaries(feats):
    # Step 27: the window is steps 3..26. Step 3 (DEBIT) is in, step 2 is out.
    r = feats.loc[(27, 10.0)]
    assert r.dest_txn_count_prev_24_steps == 1
    assert r.dest_prior_txn_count == 5
    assert r.dest_steps_since_last == 24
    assert r.dest_prior_amount_mean == pytest.approx((100 + 50 + 30 + 20 + 5) / 5)
    assert r.dest_prior_amount_max == pytest.approx(100.0)


def test_no_history_gives_zero_counts_and_null_stats(feats):
    r = feats.loc[(5, 70.0)]
    assert r.dest_seen_before == 0
    assert r.dest_prior_txn_count == 0
    assert r.dest_txn_count_prev_24_steps == 0
    for col in ["dest_steps_since_last", "dest_prior_amount_mean",
                "dest_prior_amount_max", "amount_to_dest_prior_mean"]:
        assert pd.isna(r[col]), col


def test_within_step_file_order_does_not_change_features(feats):
    # Reverse the file order inside every step; txn_ids change, features must not.
    reordered = sorted(ROWS, key=lambda r: r[0])  # stable sort by step
    by_step: dict[int, list] = {}
    for r in reordered:
        by_step.setdefault(r[0], []).append(r)
    reversed_rows = [r for s in sorted(by_step) for r in reversed(by_step[s])]
    assert reversed_rows != ROWS
    other = build(reversed_rows)
    cols = [c for c in feats.columns if c != "txn_id"]
    pd.testing.assert_frame_equal(feats[cols], other[cols])


def test_ablation_columns_and_label(feats):
    assert feats.loc[(1, 50.0), "hour_of_day"] == 0
    assert feats.loc[(27, 10.0), "hour_of_day"] == 2
    assert feats.loc[(27, 10.0), "day"] == 2
    assert feats.loc[(1, 50.0), "log_amount"] == pytest.approx(math.log(51.0))
    assert feats.loc[(27, 10.0), "isFraud"] == 1


def test_feature_sets(feats):
    banned = {"txn_id", "step", "day", "type", "isFraud", "isFlaggedFraud",
              *RECENCY_COLUMNS, *BALANCE_COLUMNS, *HOUR_COLUMNS}
    assert not banned & set(FEATURE_SET_A)
    assert set(FEATURE_SETS) == {"A", "A+recency", "A+balances", "A+hour"}
    assert FEATURE_SETS["A+recency"] == FEATURE_SET_A + RECENCY_COLUMNS
    assert FEATURE_SETS["A+balances"] == FEATURE_SET_A + BALANCE_COLUMNS
    assert FEATURE_SETS["A+hour"] == FEATURE_SET_A + HOUR_COLUMNS
    available = set(feats.columns) | set(feats.index.names)
    for name, cols in FEATURE_SETS.items():
        assert set(cols) <= available, name
