"""Load the PaySim CSV into a DuckDB database file and print a basic profile.

Why DuckDB: the CSV has ~6.4M rows (~494 MB). DuckDB streams it from disk into
a compressed columnar file, so we never hold the whole dataset in a pandas
DataFrame. Every later phase queries this file with SQL.

Run from the project root:
    python -m src.load
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "paysim.csv"
DB_PATH = ROOT / "data" / "processed" / "paysim.duckdb"

# Explicit schema instead of auto-detection: we know the columns, and this
# guarantees money columns are DOUBLE and the label columns are integers.
COLUMNS = {
    "step": "INTEGER",
    "type": "VARCHAR",
    "amount": "DOUBLE",
    "nameOrig": "VARCHAR",
    "oldbalanceOrg": "DOUBLE",
    "newbalanceOrig": "DOUBLE",
    "nameDest": "VARCHAR",
    "oldbalanceDest": "DOUBLE",
    "newbalanceDest": "DOUBLE",
    "isFraud": "INTEGER",
    "isFlaggedFraud": "INTEGER",
}


def scalar(con: duckdb.DuckDBPyConnection, query: str):
    """Run a query that returns one value. (DuckDB 2.x removed fetchone() on
    relations, so we fetch the full one-row result.)"""
    return con.sql(query).fetchall()[0][0]


def count_csv_data_lines(csv_path: Path) -> int:
    """Count data lines by streaming raw bytes, as an independent check that
    DuckDB loaded every row (no silent drops)."""
    n_newlines = 0
    with open(csv_path, "rb") as f:
        while chunk := f.read(1 << 24):  # 16 MB at a time, never the whole file
            n_newlines += chunk.count(b"\n")
    # Subtract the header line. (Assumes the file ends with a newline, which
    # we verify by comparing against the DuckDB count.)
    return n_newlines - 1


def load(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download PaySim from Kaggle and save it there."
        )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Start from a fresh file. DuckDB does not shrink a file when tables are
    # dropped or replaced, so reloading into an old file would leave it bloated.
    db_path.unlink(missing_ok=True)

    columns_sql = "{" + ", ".join(f"'{k}': '{v}'" for k, v in COLUMNS.items()) + "}"
    with duckdb.connect(str(db_path)) as con:
        # Step 1: read the CSV as-is into a TEMP table (kept in memory/spill
        # space, never written to the .duckdb file). DuckDB preserves insertion
        # order by default, so rowid here equals the line order in the file.
        con.execute(f"""
            CREATE TEMP TABLE raw_csv AS
            SELECT * FROM read_csv('{csv_path.as_posix()}', header = true,
                                   columns = {columns_sql})
        """)
        # Step 2: freeze that order as txn_id. `step` is only hourly, so many
        # transactions share a step; txn_id is the tie-breaker that later
        # window functions use to define "previous transaction".
        con.execute("""
            CREATE TABLE transactions AS
            SELECT rowid AS txn_id, * FROM raw_csv ORDER BY rowid
        """)


def profile(csv_path: Path = CSV_PATH, db_path: Path = DB_PATH) -> None:
    with duckdb.connect(str(db_path), read_only=True) as con:
        n_rows = scalar(con, "SELECT count(*) FROM transactions")
        n_lines = count_csv_data_lines(csv_path)
        print(f"Rows in DuckDB table : {n_rows:,}")
        print(f"Data lines in CSV    : {n_lines:,}  (match: {n_rows == n_lines})")

        print("\nColumn types:")
        print(con.sql("SELECT column_name, column_type FROM (DESCRIBE transactions)"))

        print("Null count per column:")
        null_exprs = ", ".join(
            f"count(*) - count({c}) AS {c}" for c in ["txn_id", *COLUMNS]
        )
        nulls = con.sql(f"SELECT {null_exprs} FROM transactions").df().T
        nulls.columns = ["nulls"]
        print(nulls.to_string())

        print("\nStep range:")
        print(con.sql("""
            SELECT min(step) AS min_step, max(step) AS max_step,
                   count(DISTINCT step) AS distinct_steps
            FROM transactions
        """))

        # Sanity check on txn_id: if file order was preserved and the file is
        # sorted by time, step never decreases as txn_id increases.
        n_backwards = scalar(con, """
            SELECT count(*) FROM (
                SELECT step, lag(step) OVER (ORDER BY txn_id) AS prev_step
                FROM transactions
            ) WHERE step < prev_step
        """)
        print(f"Rows where step goes backwards in txn_id order: {n_backwards}")

        print("\nFirst 3 rows (should match the top of the CSV):")
        print(con.sql("SELECT * FROM transactions ORDER BY txn_id LIMIT 3"))

    size_mb = db_path.stat().st_size / 1e6
    print(f"DuckDB file: {db_path.relative_to(ROOT)} ({size_mb:.0f} MB)")


if __name__ == "__main__":
    load()
    profile()
