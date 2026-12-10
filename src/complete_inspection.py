import duckdb
"""
Database Profiling & Data Quality Inspection Script

Connects to `retail_analytics.duckdb` (read-only) and prints a diagnostic report covering:
1. Table row counts across the star schema (`fact_sales` and dimension tables).
2. Distinct dimension values and valid nested hierarchies (Geography & Product).
3. Effective sales date range and active year/month coverage.
4. Min, average, max, and aggregate totals for core financial/volume metrics.
5. Data integrity checks (NULL foreign keys/metrics, revenue formula mismatches, and orphan keys).

Note: Outputs to stdout.
"""
DB_PATH = "retail_analytics.duckdb"

def get_distinct_list(con, table, column, order_by_col=None):
    order_clause = f"ORDER BY {order_by_col or column}"
    rows = con.sql(f"SELECT DISTINCT {column} FROM {table} {order_clause}").fetchall()
    return [r[0] for r in rows]

with duckdb.connect(DB_PATH, read_only=True) as con:
    print("=" * 60)
    print("1. TABLE CARDINALITY (ROW COUNTS)")
    print("=" * 60)
    tables = ["dim_customer", "dim_date", "dim_product", "dim_region", "fact_sales"]
    for t in tables:
        count = con.sql(f"SELECT COUNT(*) FROM {t}").fetchall()[0][0]
        print(f"- {t:<15}: {count:,} rows")

    print("\n" + "=" * 60)
    print("2. DISTINCT DIMENSION VALUES")
    print("=" * 60)
    dimensions = {
        "Nations (country)": ("dim_region", "country", None),
        "Markets": ("dim_region", "market", None),
        "Regions": ("dim_region", "region", None),
        "Categories": ("dim_product", "category", None),
        "Subcategories": ("dim_product", "subcategory", None),
        "Brands": ("dim_product", "brand", None),
        "Customer Types": ("dim_customer", "customer_type", None),
        "Age Groups": ("dim_customer", "age_group", None),
        "Genders": ("dim_customer", "gender", None),
        "Years": ("dim_date", "year", "year"),
        "Quarters": ("dim_date", "quarter", "quarter"),
    }

    for label, (table, col, order_col) in dimensions.items():
        vals = get_distinct_list(con, table, col, order_col)
        print(f"- {label:<20} ({len(vals)}): {vals}")

    # Category -> Subcategory hierarchy (crucial for valid nested filters)
    print("\n--- Hierarchy: Category -> Subcategory ---")
    cat_sub = con.sql("""
        SELECT category, LIST(DISTINCT subcategory ORDER BY subcategory) AS subcategories
        FROM dim_product
        GROUP BY category
        ORDER BY category
    """).fetchall()
    for cat, subs in cat_sub:
        print(f"  * {cat}: {subs}")

    # Market -> Country -> Region hierarchy
    print("\n--- Hierarchy: Market -> Country -> Region ---")
    geo_hier = con.sql("""
        SELECT market, country, LIST(DISTINCT region ORDER BY region) AS regions
        FROM dim_region
        GROUP BY market, country
        ORDER BY market, country
    """).fetchall()
    for mkt, country, regs in geo_hier:
        print(f"  * {mkt} | {country}: {regs}")

    print("\n" + "=" * 60)
    print("3. EFFECTIVE SALES TIME COVERAGE")
    print("=" * 60)
    date_coverage = con.sql("""
        SELECT 
            MIN(d.full_date) AS min_sale_date,
            MAX(d.full_date) AS max_sale_date,
            COUNT(DISTINCT d.year) AS active_years,
            COUNT(DISTINCT d.year || '-' || d.month) AS active_months
        FROM fact_sales f
        JOIN dim_date d ON f.date_id = d.date_id
    """).fetchall()[0]
    print(f"- First sale date : {date_coverage[0]}")
    print(f"- Last sale date  : {date_coverage[1]}")
    print(f"- Active years    : {date_coverage[2]} | Active months: {date_coverage[3]}")

    print("\n" + "=" * 60)
    print("4. METRIC RANGES & SUMMARY STATS (fact_sales)")
    print("=" * 60)
    metrics_stats = con.sql("""
        SELECT 
            MIN(quantity), ROUND(AVG(quantity), 2), MAX(quantity),
            ROUND(MIN(unit_price), 2), ROUND(AVG(unit_price), 2), ROUND(MAX(unit_price), 2),
            ROUND(MIN(cost), 2), ROUND(AVG(cost), 2), ROUND(MAX(cost), 2),
            ROUND(MIN(revenue), 2), ROUND(AVG(revenue), 2), ROUND(MAX(revenue), 2),
            ROUND(SUM(revenue), 2) AS total_revenue,
            ROUND(SUM(revenue - (cost * quantity)), 2) AS total_profit
        FROM fact_sales
    """).fetchall()[0]
    
    print(f"- Quantity   : min={metrics_stats[0]}, avg={metrics_stats[1]}, max={metrics_stats[2]}")
    print(f"- Unit Price : min={metrics_stats[3]}, avg={metrics_stats[4]}, max={metrics_stats[5]}")
    print(f"- Cost       : min={metrics_stats[6]}, avg={metrics_stats[7]}, max={metrics_stats[8]}")
    print(f"- Revenue    : min={metrics_stats[9]}, avg={metrics_stats[10]}, max={metrics_stats[11]}")
    print(f"- Total Revenue: {metrics_stats[12]:,.2f} | Estimated Total Profit: {metrics_stats[13]:,.2f}")

    print("\n" + "=" * 60)
    print("5. DATA QUALITY & REFERENTIAL INTEGRITY")
    print("=" * 60)
    # Check NULLs in foreign keys / metrics and formula consistency
    null_checks = con.sql("""
        SELECT 
            COUNT(*) FILTER (WHERE date_id IS NULL) AS null_date,
            COUNT(*) FILTER (WHERE product_id IS NULL) AS null_prod,
            COUNT(*) FILTER (WHERE customer_id IS NULL) AS null_cust,
            COUNT(*) FILTER (WHERE region_id IS NULL) AS null_reg,
            COUNT(*) FILTER (WHERE revenue IS NULL OR quantity IS NULL OR cost IS NULL) AS null_metrics,
            COUNT(*) FILTER (WHERE ABS(revenue - (quantity * unit_price)) > 0.01) AS revenue_mismatch
        FROM fact_sales
    """).fetchall()[0]
    print(f"- NULLs on FKs (date/prod/cust/reg) : {null_checks[0]}/{null_checks[1]}/{null_checks[2]}/{null_checks[3]}")
    print(f"- NULLs on metrics                  : {null_checks[4]}")
    print(f"- Rows where revenue != qty * price : {null_checks[5]}")

    # Check orphan foreign keys in fact_sales
    orphans = con.sql("""
        SELECT
            (SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_product p ON f.product_id = p.product_id WHERE p.product_id IS NULL) AS orphan_prod,
            (SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_customer c ON f.customer_id = c.customer_id WHERE c.customer_id IS NULL) AS orphan_cust,
            (SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_region r ON f.region_id = r.region_id WHERE r.region_id IS NULL) AS orphan_reg,
            (SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_date d ON f.date_id = d.date_id WHERE d.date_id IS NULL) AS orphan_date
    """).fetchall()[0]
    print(f"- Orphan FKs (prod/cust/reg/date)   : {orphans[0]}/{orphans[1]}/{orphans[2]}/{orphans[3]}")