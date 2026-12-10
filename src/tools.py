import re
import subprocess
import sys
import textwrap
import duckdb
from langchain_core.tools import tool

DB_PATH = "retail_analytics.duckdb"

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|COPY|CREATE|REPLACE|MERGE)\b",
    re.IGNORECASE,
)


@tool
def execute_read_sql(sql_query: str) -> str:
    """
    Executes a read-only SELECT SQL query against the DuckDB retail analytics database
    and returns the resulting rows in Markdown table format.
    Only SELECT or WITH queries are allowed.
    """
    cleaned = sql_query.strip().rstrip(";")

    if FORBIDDEN_KEYWORDS.search(cleaned):
        return (
            "SECURITY ERROR: Only read-only SELECT queries are permitted. "
            "Destructive or write operations (DROP, DELETE, UPDATE, INSERT, ALTER) are strictly blocked."
        )

    if not (cleaned.upper().startswith("SELECT") or cleaned.upper().startswith("WITH")):
        return "ERROR: Query must start with SELECT or WITH."

    try:
        with duckdb.connect(DB_PATH, read_only=True) as con:
            df = con.execute(cleaned).df()
            if df.empty:
                return "Query executed successfully, but returned 0 rows."
            if len(df) > 30:
                return (
                    f"Showing first 30 of {len(df)} rows:\n\n"
                    + df.head(30).to_markdown(index=False)
                )
            return df.to_markdown(index=False)
    except Exception as e:
        return f"SQL EXECUTION ERROR: {str(e)}. Check the schema in your domain skill and fix the SQL query."


@tool
def execute_python_stats(python_code: str) -> str:
    """
    Executes read-only Python statistical analysis (pandas, numpy, scipy.stats, statsmodels)
    with a pre-connected read-only DuckDB handle `con`. Use print(...) to return outputs.
    """
    blocked = ["import os", "import sys", "subprocess", "open(", "shutil", "pathlib", "__import__"]
    if any(b in python_code for b in blocked):
        return "SECURITY ERROR: File/OS operations are prohibited in the statistical sandbox."

    runner = f"""
    import duckdb, numpy as np, pandas as pd
    from scipy import stats
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    con = duckdb.connect({DB_PATH!r}, read_only=True)
    try:
    {textwrap.indent(python_code, '    ')}
    finally:
        con.close()
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return f"PYTHON EXECUTION ERROR: {proc.stderr.strip()}"
        output = proc.stdout.strip()
        return output if output else "Code executed successfully, but nothing was printed. Use print(...) to view results."
    except Exception as e:
        return f"PYTHON EXECUTION ERROR: {e}"