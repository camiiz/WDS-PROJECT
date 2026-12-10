import re
from pathlib import Path
import duckdb
import pandas as pd

REPO_DIR = Path("the-new-data-analyst-book")
DB_PATH = "retail_analytics.duckdb"
CORE_TABLES = {"fact_sales", "dim_customer", "dim_date", "dim_product", "dim_region"}

"""Build `retail_analytics.duckdb` from raw CSVs in `the-new-data-analyst-book`.

Rebuilds the local DuckDB star-schema database from scratch:
1. Recursively locates CSVs matching the 5 core tables (`fact_sales`, `dim_customer`,
   `dim_date`, `dim_product`, `dim_region`) and normalizes names to `snake_case`.
2. Casts `dim_date.full_date` from VARCHAR to SQL DATE.
3. Verifies table completeness and prints a schema and sample-row summary to stdout.

Outputs:
    retail_analytics.duckdb: Populated analytical database file.
"""

def clean_name(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name.strip())
    name = re.sub(r"_+", "_", name).strip("_")
    return name.lower()


def main():
    if not REPO_DIR.exists():
        raise FileNotFoundError(f"Repository folder '{REPO_DIR}' not found.")

    Path(DB_PATH).unlink(missing_ok=True)
    con = duckdb.connect(DB_PATH)

    # 1. Load only CSVs matching the 5 core star-schema tables
    for csv_path in REPO_DIR.rglob("*.csv"):
        table_name = clean_name(csv_path.stem)
        if table_name not in CORE_TABLES:
            continue

        df = pd.read_csv(csv_path)
        df.columns = [clean_name(c) for c in df.columns]
        con.register("temp_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM temp_df")
        con.unregister("temp_df")
        print(f"Loaded '{table_name}' ({len(df):,} rows)")

    # 2. Cast dim_date.full_date from VARCHAR to DATE for clean time-series queries
    con.execute("ALTER TABLE dim_date ALTER full_date TYPE DATE USING CAST(full_date AS DATE);")

    # 3. Verify loaded tables
    loaded = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    missing = CORE_TABLES - loaded
    if missing:
        print(f"[WARNING] Missing expected tables (check if they live in .xlsx): {missing}")
    else:
        print("\nSuccess! All 5 core star-schema tables loaded cleanly.")

    # 4. Print full schema & sample rows for inspection
    print("\n" + "=" * 70)
    print("DATABASE SCHEMA SUMMARY")
    print("=" * 70)
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    for tbl in tables:
        print(f"\nTABLE: {tbl}")
        cols = con.execute(f"DESCRIBE {tbl}").fetchall()
        for col_name, col_type, *_ in cols:
            print(f"  - {col_name} ({col_type})")
        sample = con.execute(f"SELECT * FROM {tbl} LIMIT 2").df()
        print(f"  Sample row 1: {sample.iloc[0].to_dict() if not sample.empty else 'EMPTY'}")

    con.close()
    print(f"\nDone! Database saved to '{DB_PATH}'.")


if __name__ == "__main__":
    main()