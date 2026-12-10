from pathlib import Path
import duckdb

DB_PATH = "retail_analytics.duckdb"
SKILL_PATH = Path("skills/db_skill_domain_1.md")

# Categorical columns worth listing distinct values for so the LLM never guesses strings
CATEGORICAL_COLS = {
    "dim_region": ["region", "country", "market"],
    "dim_product": ["category", "subcategory", "brand"],
    "dim_customer": ["age_group", "gender", "customer_type"],
    "dim_date": ["year", "quarter", "is_weekend"],
}


def build_skill_markdown():
    SKILL_PATH.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Skill: Retail Analytics Data Warehouse (`db_skill_domain_1`)",
        "Use this domain knowledge to write accurate DuckDB SQL queries against `retail_analytics.duckdb`.\n",
        "## 1. Business Glossary & Financial Formulas",
        "- **Gross Profit**: `SUM(revenue - cost)`",
        "- **Gross Profit Margin (%) / Margine di guadagno**: `(SUM(revenue - cost) / SUM(revenue)) * 100`",
        "- **Markup (%)**: `(SUM(revenue - cost) / SUM(cost)) * 100`",
        "- **Average Order Value (AOV)**: `AVG(revenue)` per transaction row in `fact_sales`",
        "- **Average Daily Sales**: `SUM(revenue) / COUNT(DISTINCT dim_date.full_date)`",
        "- **USA / United States**: Stored as `'United States'` in `dim_region.country`.\n",
        "## 2. Database Schema (DDLs & Sample Rows)",
    ]

    with duckdb.connect(DB_PATH, read_only=True) as con:
        tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
        for tbl in tables:
            cols = con.execute(f"DESCRIBE {tbl}").fetchall()
            ddl_lines = [f"  {c[0]} {c[1]}" for c in cols]
            ddl_block = f"```sql\nCREATE TABLE {tbl} (\n" + ",\n".join(ddl_lines) + "\n);\n```"

            sample_df = con.execute(f"SELECT * FROM {tbl} LIMIT 2").df()
            sample_md = sample_df.to_markdown(index=False)

            sections.append(f"### Table `{tbl}`\n{ddl_block}\n**Example Rows:**\n{sample_md}\n")

        sections.append("## 3. Distinct Values for Categorical Columns")
        for tbl, cols in CATEGORICAL_COLS.items():
            for col in cols:
                vals = [r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM {tbl} ORDER BY 1").fetchall()]
                sections.append(f"- `{tbl}.{col}`: {vals}")

    SKILL_PATH.write_text("\n".join(sections), encoding="utf-8")
    print(f"Generated domain skill file at '{SKILL_PATH}' ({SKILL_PATH.stat().st_size:,} bytes).")


if __name__ == "__main__":
    build_skill_markdown()