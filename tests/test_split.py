"""Unit tests for the chronological split (src/split.py) on a toy table."""
import duckdb
import pytest

from src.split import EXCLUDED_DAYS, SPLIT_DAYS, create_model_view, load_split

# One transaction per listed day, at the day's first step.
DAYS = [1, 12, 13, 14, 15, 18, 30, 31]
LOW_DAYS = [18, 31]


@pytest.fixture()
def con():
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE features AS
        SELECT i AS txn_id, (d - 1) * 24 + 1 AS step, d AS day,
               (i % 2)::INTEGER AS isFraud, 100.0 * d AS amount, 1 AS is_transfer
        FROM (SELECT unnest(?) AS d, generate_subscripts(?, 1) AS i)
    """, [DAYS, DAYS])
    create_model_view(con, LOW_DAYS)
    yield con
    con.close()


def test_boundaries_are_chronological_and_disjoint():
    ranges = list(SPLIT_DAYS.values())
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert lo == hi + 1  # no gap, no overlap
    assert all(d > ranges[-1][1] for d in EXCLUDED_DAYS)


def test_days_map_to_the_right_split(con):
    got = dict(con.sql("SELECT day, split FROM model_data").fetchall())
    assert got == {1: "train", 12: "train", 13: "val", 14: "val",
                   15: "test", 18: "test", 30: "test"}  # day 31 excluded


def test_low_volume_flag_and_normal_days_filter(con):
    test_all = load_split(con, "test", ["amount"])
    test_normal = load_split(con, "test", ["amount"], normal_days_only=True)
    assert sorted(test_all.day) == [15, 18, 30]
    assert sorted(test_normal.day) == [15, 30]
    assert test_all.set_index("day").low_volume_day.to_dict() == {15: False, 18: True, 30: False}


def test_load_split_returns_requested_columns_plus_keys_and_label(con):
    df = load_split(con, "train", ["amount", "is_transfer"])
    assert list(df.columns) == ["txn_id", "day", "low_volume_day", "amount",
                                "is_transfer", "isFraud"]


@pytest.mark.parametrize("bad", ["isFraud", "step", "day", "split", "txn_id",
                                 "low_volume_day", "isFlaggedFraud"])
def test_load_split_rejects_non_feature_columns(con, bad):
    with pytest.raises(ValueError):
        load_split(con, "train", ["amount", bad])


def test_load_split_rejects_unknown_split(con):
    with pytest.raises(ValueError):
        load_split(con, "holdout", ["amount"])
