"""Phase 2: exploratory data analysis (EDA) of the PaySim transactions.

Every number comes from a SQL query against the DuckDB file built in Phase 1.
Aggregation happens inside DuckDB, so at most a few thousand rows ever reach
pandas (the full table is 6.4M rows and the machine has ~8 GB RAM).

Outputs (both regenerated on every run):
    reports/figures/*.png    charts
    reports/eda_findings.md  every table behind the charts, plus key numbers

Run from the project root:
    python -m src.eda
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.reporting import Report

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "paysim.duckdb"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "eda_findings.md"

# Colors: one fixed color per class across every chart (legit = blue,
# fraud = orange), plus recessive gray chrome.
LEGIT, FRAUD = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Fraud only occurs in these two types (verified in section 2); the
# per-type deep dives below restrict to them.
FRAUD_TYPES_SQL = "type IN ('TRANSFER', 'CASH_OUT')"
CLASS_SQL = "CASE WHEN isFraud = 1 THEN 'fraud' ELSE 'legit' END AS class"

# Balances are recorded to the cent; "adds up" means within one cent, which
# absorbs floating-point noise without hiding real mismatches.
CENT = 0.01


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.sql(sql).df()


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def save(fig: plt.Figure, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------
def section_overview(con, rpt: Report) -> None:
    rpt.h2("1. Class balance")
    df = q(con, """
        SELECT count(*)                         AS transactions,
               sum(isFraud)::BIGINT             AS fraud,
               round(100 * avg(isFraud), 3)     AS fraud_pct,
               sum(isFlaggedFraud)::BIGINT      AS flagged_by_builtin_rule
        FROM transactions
    """)
    rpt.table(df)
    n, n_fraud = int(df.transactions[0]), int(df.fraud[0])
    rpt.bullets([
        f"{n_fraud:,} of {n:,} transactions are fraud "
        f"({df.fraud_pct[0]}%), about 1 in {round(n / n_fraud):,}.",
    ])


def section_by_type(con, rpt: Report) -> None:
    rpt.h2("2. Fraud by transaction type")
    df = q(con, """
        SELECT type,
               count(*)                       AS transactions,
               sum(isFraud)::BIGINT           AS fraud,
               round(100 * avg(isFraud), 3)   AS fraud_pct,
               round(100 * sum(isFraud) / (SELECT sum(isFraud) FROM transactions), 2)
                                              AS share_of_all_fraud_pct,
               sum(isFlaggedFraud)::BIGINT    AS flagged_by_builtin_rule
        FROM transactions
        GROUP BY type
        ORDER BY transactions DESC
    """)
    rpt.table(df)
    with_fraud = df[df.fraud > 0]
    n_sub, f_sub = with_fraud.transactions.sum(), with_fraud.fraud.sum()
    rpt.bullets([
        f"Fraud occurs only in: {', '.join(with_fraud.type)}. "
        f"Types with zero fraud: {', '.join(df[df.fraud == 0].type)}.",
        f"Restricted to {' + '.join(with_fraud.type)}: {n_sub:,} transactions, "
        f"fraud rate {100 * f_sub / n_sub:.3f}%.",
    ])


def section_time(con, rpt: Report) -> None:
    rpt.h2("3. Volume and fraud over time")
    rpt.text("`step` is one simulated hour. Day = (step - 1) // 24 + 1.")
    per_step = q(con, """
        SELECT step,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud
        FROM transactions
        GROUP BY step
        ORDER BY step
    """)
    # Every step from 1 to max must be present, or the per-step plot would
    # silently skip gaps.
    assert per_step.step.tolist() == list(range(1, per_step.step.max() + 1))

    per_day = q(con, """
        SELECT (step - 1) // 24 + 1                AS day,
               count(DISTINCT step)                AS steps,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud,
               round(100 * avg(isFraud), 3)        AS fraud_pct
        FROM transactions
        GROUP BY day
        ORDER BY day
    """)

    n_steps = len(per_step)
    only_fraud = per_step[per_step.legit == 0]
    rpt.bullets([
        f"{n_steps} steps (1..{per_step.step.max()}), all present.",
        f"Fraud per step: min {per_step.fraud.min()}, median "
        f"{per_step.fraud.median():g}, max {per_step.fraud.max()}. "
        f"Fraud per day: min {per_day.fraud.min()}, max {per_day.fraud.max()}.",
        f"Legit per step: min {per_step.legit.min()}, median "
        f"{per_step.legit.median():g}, max {per_step.legit.max():,}. "
        f"Legit per day: min {per_day.legit.min():,}, max {per_day.legit.max():,}.",
        f"{len(only_fraud)} of {n_steps} steps "
        f"({100 * len(only_fraud) / n_steps:.1f}%) contain zero legit transactions "
        f"(every transaction in them is fraud).",
        f"Daily fraud rate ranges from {per_day.fraud_pct.min()}% "
        f"(day {per_day.loc[per_day.fraud_pct.idxmin(), 'day']}) to "
        f"{per_day.fraud_pct.max()}% (day {per_day.loc[per_day.fraud_pct.idxmax(), 'day']}).",
    ])
    rpt.table(per_day)

    # Figure: counts per step (log scale) and fraud share per step.
    x = (per_step.step - 1) / 24 + 1  # fractional day, so ticks read as days
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(x, per_step.legit.where(per_step.legit > 0), color=LEGIT, lw=1.0,
             label="Legit")
    ax1.plot(x, per_step.fraud.where(per_step.fraud > 0), color=FRAUD, lw=1.0,
             label="Fraud")
    ax1.set_yscale("log")
    ax1.set_ylabel("Transactions per step (log)")
    ax1.set_title("Fraud volume is flat; legit volume collapses on many days")
    ax1.legend(loc="upper right", ncols=2)
    ax1.text(0.0, -0.02, "Gaps in a line are steps with zero transactions of that "
             "class (log scale cannot show 0).",
             transform=ax1.transAxes, va="top", fontsize=8, color=INK_2)
    share = 100 * per_step.fraud / (per_step.fraud + per_step.legit)
    ax2.plot(x, share, color=FRAUD, lw=1.0)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Fraud share of step (%)")
    ax2.set_xlabel("Day (24 hourly steps per day)")
    ax2.set_xticks(range(1, 33, 2))
    ax2.set_xlim(1, x.max() + 1 / 24)
    fig.tight_layout()
    rpt.figure(save(fig, "01_volume_over_time.png"),
               "Transactions per step by class, and fraud share per step")


def section_hour_of_day(con, rpt: Report) -> None:
    rpt.h2("4. Hour of day")
    rpt.text("hour_of_day = (step - 1) % 24. This assumes step 1 is the first hour "
             "of a day; the data does not say which clock hour step 1 is.")
    df = q(con, """
        SELECT (step - 1) % 24                     AS hour_of_day,
               count(*) FILTER (WHERE isFraud = 0) AS legit,
               count(*) FILTER (WHERE isFraud = 1) AS fraud,
               round(100 * avg(isFraud), 3)        AS fraud_pct
        FROM transactions
        GROUP BY hour_of_day
        ORDER BY hour_of_day
    """)
    rpt.bullets([
        f"Fraud per hour-of-day: min {df.fraud.min()}, max {df.fraud.max()} "
        f"(max/min = {df.fraud.max() / df.fraud.min():.2f}).",
        f"Legit per hour-of-day: min {df.legit.min():,}, max {df.legit.max():,} "
        f"(max/min = {df.legit.max() / df.legit.min():.0f}).",
        f"Fraud rate peaks at hour {df.loc[df.fraud_pct.idxmax(), 'hour_of_day']} "
        f"({df.fraud_pct.max()}%) and is lowest at hour "
        f"{df.loc[df.fraud_pct.idxmin(), 'hour_of_day']} ({df.fraud_pct.min()}%).",
    ])
    rpt.table(df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(df.hour_of_day, df.legit, color=LEGIT, lw=2, marker="o", ms=4, label="Legit")
    ax1.plot(df.hour_of_day, df.fraud, color=FRAUD, lw=2, marker="o", ms=4, label="Fraud")
    ax1.set_yscale("log")
    ax1.set_ylabel("Transactions (log)")
    ax1.set_title("Legit follows a daily cycle; fraud does not")
    ax1.legend(loc="center right", ncols=2)
    ax2.bar(df.hour_of_day, df.fraud_pct, color=FRAUD, width=0.8)
    ax2.set_ylabel("Fraud rate (%)")
    ax2.set_xlabel("Hour of day = (step - 1) % 24")
    ax2.set_xticks(range(0, 24))
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    rpt.figure(save(fig, "02_hour_of_day.png"),
               "Transactions and fraud rate by hour of day")


def section_amounts(con, rpt: Report) -> None:
    rpt.h2("5. Transaction amounts (TRANSFER and CASH_OUT)")
    df = q(con, f"""
        SELECT type, {CLASS_SQL},
               count(*)                                     AS n,
               min(amount)                                  AS min,
               round(quantile_cont(amount, 0.5), 2)         AS median,
               round(avg(amount), 2)                        AS mean,
               max(amount)                                  AS max,
               count(*) FILTER (WHERE amount = 0)           AS amount_zero,
               count(*) FILTER (WHERE amount = 10000000)    AS exactly_10m,
               count(*) FILTER (WHERE amount > 10000000)    AS above_10m
        FROM transactions
        WHERE {FRAUD_TYPES_SQL}
        GROUP BY ALL
        ORDER BY type DESC, class
    """)
    rpt.table(df)
    fraud = df[df["class"] == "fraud"]
    legit = df[df["class"] == "legit"]
    rpt.bullets([
        f"Largest fraud amount: {fraud['max'].max():,.2f}; "
        f"{fraud.exactly_10m.sum()} frauds are exactly 10,000,000 and "
        f"{fraud.above_10m.sum()} exceed it. Largest legit amount: {legit['max'].max():,.2f} "
        f"({legit.above_10m.sum():,} legit transactions exceed 10,000,000).",
        f"{fraud.amount_zero.sum()} fraud transactions have amount = 0 "
        f"(legit: {legit.amount_zero.sum()}). They are listed below.",
    ])
    zero = q(con, """
        SELECT txn_id, step, type, nameOrig, oldbalanceOrg, newbalanceOrig,
               nameDest, oldbalanceDest, newbalanceDest
        FROM transactions
        WHERE amount = 0
        ORDER BY txn_id
    """)
    rpt.table(zero)

    # Histogram over log10(amount), computed in SQL: 10 bins per power of 10.
    # Amount 0 has no log, so the zero-amount rows above are excluded here.
    hist = q(con, f"""
        SELECT type, {CLASS_SQL},
               floor(log10(amount) * 10)::INTEGER AS bin,
               count(*) AS n
        FROM transactions
        WHERE {FRAUD_TYPES_SQL} AND amount > 0
        GROUP BY ALL
    """)
    lo, hi = hist.bin.min(), hist.bin.max()
    edges = 10.0 ** (np.arange(lo, hi + 2) / 10)
    # Almost nothing is below 10, so the x-axis starts there; the count of
    # hidden transactions is printed on each panel rather than silently cut.
    x_min, first_shown_bin = 10, 10  # bin 10 starts at 10**(10/10) = 10
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, t in zip(axes, ["TRANSFER", "CASH_OUT"]):
        n_hidden = int(hist[(hist.type == t) & (hist.bin < first_shown_bin)].n.sum())
        ax.text(0.01, -0.2, f"{n_hidden:,} {t} transactions with 0 < amount < "
                f"{x_min} not shown.", transform=ax.transAxes, fontsize=8, color=INK_2)
        for cls, color, label in [("legit", LEGIT, "Legit"), ("fraud", FRAUD, "Fraud")]:
            h = hist[(hist.type == t) & (hist["class"] == cls)]
            counts = h.set_index("bin").n.reindex(range(lo, hi + 1), fill_value=0)
            ax.stairs(100 * counts.to_numpy() / counts.sum(), edges, color=color,
                      lw=2, label=label)
        ax.axvline(1e7, color=INK_2, lw=0.8)
        ax.text(1e7, ax.get_ylim()[1] * 0.98, " 10M", color=INK_2, fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xlim(x_min, edges[-1])
        ax.set_title(t)
        ax.set_xlabel("Amount (log scale)")
    axes[0].set_ylabel("% of the class's transactions")
    axes[0].legend(loc="upper left")
    fig.suptitle("Amount distribution by class (amount > 0)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    rpt.figure(save(fig, "03_amount_distribution.png"),
               "Amount distribution, legit vs fraud, TRANSFER and CASH_OUT")


# Indicator definitions shared by the table and the chart. Each is a boolean
# SQL expression evaluated per transaction; the table reports % true.
BALANCE_INDICATORS = {
    "amount_eq_sender_balance": f"abs(amount - oldbalanceOrg) < {CENT}",
    "sender_balance_adds_up": f"abs(oldbalanceOrg - amount - newbalanceOrig) < {CENT}",
    "amount_gt_sender_balance": "amount > oldbalanceOrg",
    "sender_old_balance_zero": "oldbalanceOrg = 0",
    "dest_balances_both_zero": "oldbalanceDest = 0 AND newbalanceDest = 0",
    "dest_balance_adds_up": f"abs(oldbalanceDest + amount - newbalanceDest) < {CENT}",
}
BALANCE_LABELS = {
    "amount_eq_sender_balance": "amount = sender's old balance",
    "sender_balance_adds_up": "old - amount = new (sender)",
    "amount_gt_sender_balance": "amount > sender's old balance",
    "sender_old_balance_zero": "sender's old balance = 0",
    "dest_balances_both_zero": "dest old & new balance both 0",
    "dest_balance_adds_up": "old + amount = new (dest)",
}


def section_balances(con, rpt: Report) -> None:
    rpt.h2("6. Balance-column patterns (TRANSFER and CASH_OUT)")
    rpt.text("Each column is the % of transactions where the condition holds. "
             f"\"Adds up\" means within {CENT} (one cent). Definitions:")
    rpt.bullets([f"`{k}`: `{v}`" for k, v in BALANCE_INDICATORS.items()])
    cols = ",\n".join(f"round(100 * avg(({expr})::INTEGER), 2) AS {name}"
                      for name, expr in BALANCE_INDICATORS.items())
    df = q(con, f"""
        SELECT type, {CLASS_SQL}, count(*) AS n,
               {cols}
        FROM transactions
        WHERE {FRAUD_TYPES_SQL}
        GROUP BY ALL
        ORDER BY type DESC, class
    """)
    rpt.table(df)

    names = list(BALANCE_INDICATORS)
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, t in zip(axes, ["TRANSFER", "CASH_OUT"]):
        for cls, color, label, off in [("legit", LEGIT, "Legit", -0.2),
                                       ("fraud", FRAUD, "Fraud", 0.2)]:
            row = df[(df.type == t) & (df["class"] == cls)].iloc[0]
            ax.barh(y + off, [row[n] for n in names], height=0.36, color=color,
                    label=label)
        ax.set_title(t)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of transactions where condition holds")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [BALANCE_LABELS[n] for n in names])
    axes[0].invert_yaxis()
    fig.suptitle("Balance columns separate the classes almost perfectly",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2)
    rpt.figure(save(fig, "04_balance_patterns.png"),
               "Balance-column indicator rates, legit vs fraud")


def section_flag_rule(con, rpt: Report) -> None:
    rpt.h2("7. The built-in isFlaggedFraud rule")
    rpt.text("The dataset documentation describes isFlaggedFraud as flagging "
             "attempts to transfer more than 200,000 in one transaction.")
    confusion = q(con, """
        SELECT isFraud, isFlaggedFraud, count(*) AS n
        FROM transactions
        GROUP BY ALL
        ORDER BY ALL
    """)
    rpt.table(confusion)
    big = q(con, """
        SELECT count(*) FILTER (WHERE amount > 200000)                      AS transfers_over_200k,
               count(*) FILTER (WHERE amount > 200000 AND isFlaggedFraud = 1) AS flagged_among_them,
               min(amount) FILTER (WHERE isFlaggedFraud = 1)                AS min_flagged_amount,
               max(amount) FILTER (WHERE isFlaggedFraud = 1)                AS max_flagged_amount
        FROM transactions
        WHERE type = 'TRANSFER'
    """)
    rpt.table(big)
    c = confusion.set_index(["isFraud", "isFlaggedFraud"]).n
    tp = int(c.get((1, 1), 0))
    fp = int(c.get((0, 1), 0))
    n_fraud = int(c.xs(1, level="isFraud").sum())
    rpt.bullets([
        f"Recall of the rule: {tp} / {n_fraud:,} frauds = {100 * tp / n_fraud:.2f}%. "
        f"Precision: {tp} / {tp + fp} flags = {100 * tp / (tp + fp):.0f}%.",
        f"Only {int(big.flagged_among_them[0])} of {int(big.transfers_over_200k[0]):,} "
        f"TRANSFERs over 200,000 are flagged, so the column does not follow its "
        f"documented rule.",
    ])


def section_account_history(con, rpt: Report) -> None:
    rpt.h2("8. Account history (has this account appeared before?)")
    rpt.text("\"Seen before\" = the account appeared earlier, in the same role "
             "(sender as sender, destination as destination), ordering by txn_id "
             "(file order, which never goes backwards in step).")
    counts = q(con, """
        SELECT count(DISTINCT nameOrig) AS distinct_senders,
               count(DISTINCT nameDest) AS distinct_destinations,
               count(*)                 AS transactions
        FROM transactions
    """)
    rpt.table(counts)
    df = q(con, f"""
        WITH h AS (
            SELECT type, isFraud,
                   row_number() OVER (PARTITION BY nameOrig ORDER BY txn_id) > 1
                       AS sender_seen_before,
                   row_number() OVER (PARTITION BY nameDest ORDER BY txn_id) > 1
                       AS dest_seen_before
            FROM transactions
        )
        SELECT type, {CLASS_SQL}, count(*) AS n,
               round(100 * avg(sender_seen_before::INTEGER), 3) AS sender_seen_before_pct,
               round(100 * avg(dest_seen_before::INTEGER), 2)   AS dest_seen_before_pct
        FROM h
        WHERE {FRAUD_TYPES_SQL}
        GROUP BY ALL
        ORDER BY type DESC, class
    """)
    rpt.table(df)
    multi = q(con, """
        SELECT n_fraud AS frauds_received, count(*) AS destination_accounts
        FROM (SELECT nameDest, sum(isFraud)::BIGINT AS n_fraud
              FROM transactions GROUP BY nameDest)
        WHERE n_fraud > 0
        GROUP BY n_fraud
        ORDER BY n_fraud
    """)
    rpt.text("Destination accounts by number of frauds received:")
    rpt.table(multi)

    groups = [("sender_seen_before_pct", "Sender seen before"),
              ("dest_seen_before_pct", "Destination seen before")]
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, t in zip(axes, ["TRANSFER", "CASH_OUT"]):
        for cls, color, label, off in [("legit", LEGIT, "Legit", -0.2),
                                       ("fraud", FRAUD, "Fraud", 0.2)]:
            row = df[(df.type == t) & (df["class"] == cls)].iloc[0]
            vals = [row[g] for g, _ in groups]
            bars = ax.bar(x + off, vals, width=0.36, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:g}%" for v in vals], padding=2,
                         fontsize=8, color=INK)
        ax.set_title(t)
        ax.set_xticks(x, [g[1] for g in groups])
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of transactions")
    axes[0].legend(loc="upper left")
    fig.suptitle("Fraud TRANSFERs go to never-before-seen destinations",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    rpt.figure(save(fig, "05_account_history.png"),
               "Share of transactions whose sender / destination appeared before")


def section_file_order(con, rpt: Report) -> None:
    rpt.h2("9. How fraud TRANSFERs and CASH_OUTs are linked")
    rpt.text("PaySim's fraud pattern is described as: take over an account, "
             "TRANSFER the funds out, then CASH_OUT. Two ways to look for that link:")
    by_id = q(con, """
        SELECT count(*) AS fraud_transfers,
               count(*) FILTER (WHERE nameDest IN (
                   SELECT nameOrig FROM transactions WHERE type = 'CASH_OUT' AND isFraud = 1
               )) AS dest_is_sender_of_a_fraud_cashout
        FROM transactions
        WHERE type = 'TRANSFER' AND isFraud = 1
    """)
    rpt.text("(a) By account ID: is a fraud TRANSFER's destination ever the sender "
             "of a fraud CASH_OUT?")
    rpt.table(by_id)
    by_order = q(con, f"""
        SELECT {CLASS_SQL.replace('isFraud', 't.isFraud')},
               count(*) AS transfers,
               count(*) FILTER (WHERE nxt.type = 'CASH_OUT' AND nxt.isFraud = 1
                                  AND nxt.amount = t.amount)
                   AS next_row_is_fraud_cashout_same_amount,
               count(*) FILTER (WHERE nxt.type = 'CASH_OUT' AND nxt.amount = t.amount)
                   AS next_row_is_any_cashout_same_amount
        FROM transactions t
        LEFT JOIN transactions nxt ON nxt.txn_id = t.txn_id + 1
        WHERE t.type = 'TRANSFER'
        GROUP BY ALL
        ORDER BY class
    """)
    rpt.text("(b) By file order: is the very next row (txn_id + 1) a CASH_OUT "
             "of the same amount? Legit TRANSFERs shown as a baseline.")
    rpt.table(by_order)
    f = by_order[by_order["class"] == "fraud"].iloc[0]
    rpt.bullets([
        f"By account ID: {by_id.iloc[0].dest_is_sender_of_a_fraud_cashout} of "
        f"{by_id.iloc[0].fraud_transfers:,} fraud TRANSFERs link to a fraud CASH_OUT.",
        f"By file order: {f.next_row_is_fraud_cashout_same_amount:,} of {f.transfers:,} "
        f"fraud TRANSFERs ({100 * f.next_row_is_fraud_cashout_same_amount / f.transfers:.1f}%) "
        f"are immediately followed by a fraud CASH_OUT of the same amount.",
    ])


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found. Run `python -m src.load` first.")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()
    rpt = Report("PaySim EDA findings", "python -m src.eda",
                 "data/processed/paysim.duckdb")
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        section_overview(con, rpt)
        section_by_type(con, rpt)
        section_time(con, rpt)
        section_hour_of_day(con, rpt)
        section_amounts(con, rpt)
        section_balances(con, rpt)
        section_flag_rule(con, rpt)
        section_account_history(con, rpt)
        section_file_order(con, rpt)
    rpt.write(REPORT_PATH)
    print(f"\nWrote {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
