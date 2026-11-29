"""Phase 4: chronological train / validation / test split.

Rows are assigned by day (24 steps), and training days always come before
validation days, which come before test days, so no model ever learns from
the future. Feature history is already strictly backward-looking (Phase 3),
so validation and test rows may use history from earlier splits, as a live
system would.

Boundaries (every number behind them is in reports/split_summary.md):
    train = days 1-12, validation = days 13-14, test = days 15-30.
  - Day 31 is excluded: it has fraud and zero legit transactions, so no
    metric on it means anything.
  - Legit volume collapses on 17 "low-volume" days (Phase 3 profile). A naive
    "last five days" test set would contain only such days, leaving nothing
    for the normal-days-only results Phase 6 must report. Starting the test
    at day 15 puts three normal-volume days (15-17) in it while keeping
    days 1-12 for training.

Outputs:
    view `model_data` in data/processed/paysim.duckdb: the feature table plus
        `split` and `low_volume_day` columns, with day 31 left out
    reports/split_summary.md, reports/figures/06_time_split.png

Run from the project root:
    python -m src.split
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import pandas as pd

from src.features import FEATURE_SETS, LOW_VOLUME_LEGIT_PER_DAY
from src.plotting import FRAUD, INK_2, LEGIT, save, setup_matplotlib
from src.reporting import Report

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "paysim.duckdb"
REPORT_PATH = ROOT / "reports" / "split_summary.md"

# Inclusive day ranges. Phase 5 and 6 read splits only through this module.
SPLIT_DAYS = {"train": (1, 12), "val": (13, 14), "test": (15, 30)}
EXCLUDED_DAYS = (31,)

# Alternatives that were compared before choosing SPLIT_DAYS; the report
# recomputes their numbers so the choice can be checked.
CANDIDATE_SPLITS = {
    "naive (last 5 days test)": {"train": (1, 20), "val": (21, 25), "test": (26, 30)},
    "T": {"train": (1, 14), "val": (15, 16), "test": (17, 30)},
    "S (chosen)": SPLIT_DAYS,
    "U": {"train": (1, 10), "val": (11, 12), "test": (13, 30)},
}


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.sql(sql).df()


def split_case_sql(split_days: dict) -> str:
    whens = " ".join(f"WHEN day BETWEEN {lo} AND {hi} THEN '{name}'"
                     for name, (lo, hi) in split_days.items())
    return f"CASE {whens} END"


def low_volume_days(con) -> list[int]:
    """Days whose legit volume across ALL types is below the Phase 3
    threshold. Used only to stratify evaluation, never as a model input."""
    df = q(con, f"""
        SELECT (step - 1) // 24 + 1 AS day
        FROM transactions
        GROUP BY day
        HAVING count(*) FILTER (WHERE isFraud = 0) < {LOW_VOLUME_LEGIT_PER_DAY}
        ORDER BY day
    """)
    return [int(d) for d in df.day]


def create_model_view(con, low_days: list[int]) -> None:
    con.execute(f"""
        CREATE OR REPLACE VIEW model_data AS
        SELECT f.*,
               {split_case_sql(SPLIT_DAYS)}             AS split,
               day IN ({", ".join(map(str, low_days))}) AS low_volume_day
        FROM features AS f
        WHERE day NOT IN ({", ".join(map(str, EXCLUDED_DAYS))})
    """)


def load_split(con, split: str, columns: list[str],
               normal_days_only: bool = False) -> pd.DataFrame:
    """Rows of one split with the requested feature columns, plus txn_id,
    day, low_volume_day and the label isFraud, ordered by txn_id."""
    if split not in SPLIT_DAYS:
        raise ValueError(f"unknown split {split!r}")
    allowed = {c for cols in FEATURE_SETS.values() for c in cols}
    unknown = set(columns) - allowed
    if unknown:
        raise ValueError(f"not a feature column: {sorted(unknown)}")
    cols = ", ".join(dict.fromkeys(["txn_id", "day", "low_volume_day", *columns, "isFraud"]))
    where = f"split = '{split}'" + (" AND NOT low_volume_day" if normal_days_only else "")
    return con.sql(f"SELECT {cols} FROM model_data WHERE {where} ORDER BY txn_id").df()


# ----------------------------------------------------------------------------
# Report sections
# ----------------------------------------------------------------------------
def section_definition(con, rpt: Report) -> None:
    rpt.h2("1. Splits and fraud base rates")
    df = q(con, f"""
        SELECT split,
               min(day) || '-' || max(day)        AS days,
               min(step) || '-' || max(step)      AS steps,
               count(*)                           AS rows,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud,
               round(100 * avg(isFraud), 3)       AS fraud_pct,
               round(100 * sum(isFraud) / (SELECT sum(isFraud) FROM features), 1)
                                                  AS share_of_all_fraud_pct
        FROM model_data
        GROUP BY split
        ORDER BY min(step)
    """)
    rpt.table(df)
    excl = q(con, f"""
        SELECT count(*) AS rows,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud
        FROM features WHERE day IN ({", ".join(map(str, EXCLUDED_DAYS))})
    """).iloc[0]
    rpt.bullets([
        f"{row.split}: fraud rate {row.fraud_pct}%, about 1 in "
        f"{round(row.rows / row.fraud):,} transactions." for row in df.itertuples()
    ] + [
        f"Excluded day(s) {', '.join(map(str, EXCLUDED_DAYS))}: {int(excl.rows):,} rows, "
        f"{int(excl.legit)} legit, {int(excl.fraud)} fraud. With no legit "
        f"transactions, precision and false-positive rates are undefined there.",
    ])


def section_periods(con, rpt: Report, low_days: list[int]) -> None:
    rpt.h2("2. Base rates on normal vs low-volume days")
    rpt.text(f"Low-volume days (legit volume across all types < "
             f"{LOW_VOLUME_LEGIT_PER_DAY:,}/day): {', '.join(map(str, low_days))}. "
             "Phase 6 reports every model on all days and on normal days only.")
    df = q(con, """
        SELECT split,
               CASE WHEN low_volume_day THEN 'low' ELSE 'normal' END AS period,
               string_agg(DISTINCT day::VARCHAR, ', ' ORDER BY day::VARCHAR) AS days,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud,
               round(100 * avg(isFraud), 3)        AS fraud_pct
        FROM model_data
        GROUP BY split, period
        ORDER BY min(step), period DESC
    """)
    # string_agg sorts day numbers as text; re-sort them numerically.
    df["days"] = [", ".join(sorted(s.split(", "), key=int)) for s in df.days]
    rpt.table(df)
    test = df[df.split == "test"].set_index("period")
    rpt.bullets([
        f"Test fraud rate is {test.loc['normal', 'fraud_pct']}% on its normal days and "
        f"{test.loc['low', 'fraud_pct']}% on its low-volume days, so a precision "
        f"number from one does not transfer to the other.",
    ])


def section_candidates(con, rpt: Report) -> None:
    rpt.h2("3. Candidate boundaries considered")
    rpt.text("Same data, different day ranges (day 31 excluded throughout). "
             "\"normal-day fraud\" counts frauds on normal-volume days, the rows "
             "behind Phase 6's normal-days-only results.")
    rows = []
    for name, sd in CANDIDATE_SPLITS.items():
        df = q(con, f"""
            SELECT {split_case_sql(sd)} AS split,
                   count(*) FILTER (WHERE isFraud = 1)                        AS fraud,
                   round(100 * avg(isFraud), 3)                               AS fraud_pct,
                   count(*) FILTER (WHERE isFraud = 1 AND NOT low_volume_day) AS normal_day_fraud
            FROM model_data
            GROUP BY ALL
        """).set_index("split")
        rows.append({
            "candidate": name,
            "days train / val / test": " / ".join(f"{lo}-{hi}" for lo, hi in sd.values()),
            "train_fraud": int(df.loc["train", "fraud"]),
            "val_fraud_pct": df.loc["val", "fraud_pct"],
            "test_fraud_pct": df.loc["test", "fraud_pct"],
            "val_normal_day_fraud": int(df.loc["val", "normal_day_fraud"]),
            "test_normal_day_fraud": int(df.loc["test", "normal_day_fraud"]),
        })
    rpt.table(pd.DataFrame(rows))


def section_checks(con, rpt: Report) -> None:
    rpt.h2("4. Checks")
    c = q(con, f"""
        SELECT (SELECT count(*) FROM features)                                   AS feature_rows,
               (SELECT count(*) FROM model_data)                                 AS model_rows,
               (SELECT count(*) FROM features
                WHERE day IN ({", ".join(map(str, EXCLUDED_DAYS))}))             AS excluded_rows,
               (SELECT count(*) FROM model_data WHERE split IS NULL)             AS unassigned_rows,
               (SELECT count(DISTINCT txn_id) FROM model_data)                   AS distinct_txn_ids
    """).iloc[0]
    order = q(con, """
        SELECT split, min(step) AS first_step, max(step) AS last_step,
               count(DISTINCT isFraud) AS classes_present
        FROM model_data GROUP BY split ORDER BY min(step)
    """)
    assert c.unassigned_rows == 0, "rows without a split"
    assert c.model_rows + c.excluded_rows == c.feature_rows, "rows lost or duplicated"
    assert c.distinct_txn_ids == c.model_rows, "a transaction appears twice"
    assert order.split.tolist() == list(SPLIT_DAYS), "splits out of order"
    assert (order.first_step.iloc[1:].to_numpy() > order.last_step.iloc[:-1].to_numpy()).all(), \
        "splits overlap in time"
    assert (order.classes_present == 2).all(), "a split is missing a class"
    rpt.table(order)
    rpt.bullets([
        f"Every row is in exactly one split: {int(c.model_rows):,} assigned + "
        f"{int(c.excluded_rows):,} excluded = {int(c.feature_rows):,} feature rows.",
        "Each split starts after the previous one ends (no shared steps), and "
        "every split contains both classes.",
    ])


def section_cold_start(con, rpt: Report) -> None:
    rpt.h2("5. Cold start in the first training day")
    df = q(con, """
        SELECT CASE WHEN day = 1 THEN 'day 1' ELSE 'days 2-12' END AS days,
               round(100 * avg(dest_seen_before) FILTER (WHERE isFraud = 0), 1)
                   AS legit_dest_seen_before_pct,
               round(100 * avg(dest_seen_before) FILTER (WHERE isFraud = 1), 1)
                   AS fraud_dest_seen_before_pct
        FROM model_data WHERE split = 'train'
        GROUP BY ALL ORDER BY days
    """)
    rpt.table(df)
    rpt.text("Day 1 has no earlier history, so receivers look newer than they are. "
             "The effect is limited to day 1 and is kept in training (it only makes "
             "\"new receiver\" slightly less clean for legit rows).")


def figure_timeline(con, rpt: Report) -> None:
    per_day = q(con, """
        SELECT day,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud
        FROM features GROUP BY day ORDER BY day
    """)
    bands = [(f"Train (days {lo}-{hi})" if name == "train" else
              "Val" if name == "val" else f"Test (days {lo}-{hi})", lo, hi)
             for name, (lo, hi) in SPLIT_DAYS.items()]
    bands += [("Excl.", d, d) for d in EXCLUDED_DAYS]
    tints = ["#f3f3f3", "#e6e6e6", "#f3f3f3", "#ffffff"]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for (label, lo, hi), tint in zip(bands, tints):
        ax.axvspan(lo - 0.5, hi + 0.5, color=tint, zorder=0, lw=0)
        ax.axvline(lo - 0.5, color=INK_2, lw=0.8, zorder=1)
        ax.text((lo + hi) / 2, 1.01, label, transform=trans, ha="center",
                va="bottom", fontsize=9, color=INK_2)
    ax.plot(per_day.day, per_day.legit.where(per_day.legit > 0), color=LEGIT, lw=2,
            marker="o", ms=4, label="Legit", zorder=3)
    ax.plot(per_day.day, per_day.fraud, color=FRAUD, lw=2, marker="o", ms=4,
            label="Fraud", zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0.5, per_day.day.max() + 0.5)
    ax.set_xticks(range(1, int(per_day.day.max()) + 1, 2))
    ax.set_xlabel("Day")
    ax.set_ylabel("TRANSFER + CASH_OUT per day (log)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=2)  # empty area: legit drops after day 17
    ax.set_title("Chronological split: test includes normal days 15-17 and the "
                 "low-volume tail", pad=22)
    fig.tight_layout()
    rpt.figure(save(fig, "06_time_split.png"),
               "Daily legit and fraud counts with train, validation and test periods")


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found. Run `python -m src.load` first.")
    setup_matplotlib()
    rpt = Report("PaySim train / validation / test split", "python -m src.split",
                 "data/processed/paysim.duckdb")
    with duckdb.connect(str(DB_PATH)) as con:
        low_days = low_volume_days(con)
        create_model_view(con, low_days)
        section_definition(con, rpt)
        section_periods(con, rpt, low_days)
        section_candidates(con, rpt)
        section_checks(con, rpt)
        section_cold_start(con, rpt)
        figure_timeline(con, rpt)
    rpt.write(REPORT_PATH)
    print(f"\nWrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
