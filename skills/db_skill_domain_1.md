# Skill: Retail Analytics Data Warehouse (`db_skill_domain_1`)
Use this domain knowledge to write accurate DuckDB SQL queries against `retail_analytics.duckdb`.

## 1. Business Glossary & Financial Formulas
- **Gross Profit**: `SUM(revenue - cost)`
- **Gross Profit Margin (%) / Margine di guadagno**: `(SUM(revenue - cost) / SUM(revenue)) * 100`
- **Markup (%)**: `(SUM(revenue - cost) / SUM(cost)) * 100`
- **Average Order Value (AOV)**: `AVG(revenue)` per transaction row in `fact_sales`
- **Average Daily Sales**: `SUM(revenue) / COUNT(DISTINCT dim_date.full_date)`
- **USA / United States**: Stored as `'United States'` in `dim_region.country`
- **Total Units Sold**: Always `SUM(fact_sales.quantity)` (do NOT use `COUNT(*)` of `dim_product`).
- **Average Daily Sales**: `SUM(fact_sales.revenue) / COUNT(DISTINCT dim_date.full_date)` (do NOT use `AVG(fact_sales.revenue)`).
- **Strict Schema Grounding**: Only query columns explicitly listed in the `CREATE TABLE` DDLs above. Never invent or approximate columns that do not exist (such as `discount`, `tax`, or `shipping_cost`).

## 2. Database Schema (DDLs & Sample Rows)
### Table `dim_customer`
```sql
CREATE TABLE dim_customer (
  customer_id VARCHAR,
  customer_name VARCHAR,
  age_group VARCHAR,
  gender VARCHAR,
  customer_type VARCHAR
);
```
**Example Rows:**
| customer_id   | customer_name    | age_group   | gender   | customer_type   |
|:--------------|:-----------------|:------------|:---------|:----------------|
| C0001         | David Taylor     | 35-44       | M        | Retail          |
| C0002         | Matthew Thompson | 45-54       | F        | Retail          |

### Table `dim_date`
```sql
CREATE TABLE dim_date (
  date_id BIGINT,
  full_date DATE,
  year BIGINT,
  month BIGINT,
  month_name VARCHAR,
  quarter VARCHAR,
  day BIGINT,
  day_of_week VARCHAR,
  week_of_year BIGINT,
  is_weekend BOOLEAN
);
```
**Example Rows:**
|   date_id | full_date           |   year |   month | month_name   | quarter   |   day | day_of_week   |   week_of_year | is_weekend   |
|----------:|:--------------------|-------:|--------:|:-------------|:----------|------:|:--------------|---------------:|:-------------|
|  20230101 | 2023-01-01 00:00:00 |   2023 |       1 | January      | Q1        |     1 | Sunday        |             52 | True         |
|  20230102 | 2023-01-02 00:00:00 |   2023 |       1 | January      | Q1        |     2 | Monday        |              1 | False        |

### Table `dim_product`
```sql
CREATE TABLE dim_product (
  product_id VARCHAR,
  product_name VARCHAR,
  category VARCHAR,
  subcategory VARCHAR,
  brand VARCHAR
);
```
**Example Rows:**
| product_id   | product_name        | category    | subcategory   | brand     |
|:-------------|:--------------------|:------------|:--------------|:----------|
| P001         | Mechanical Keyboard | Accessories | Keyboards     | ProLine   |
| P002         | External SSD 1TB    | Storage     | Storage       | UltraGear |

### Table `dim_region`
```sql
CREATE TABLE dim_region (
  region_id VARCHAR,
  region VARCHAR,
  country VARCHAR,
  market VARCHAR
);
```
**Example Rows:**
| region_id   | region   | country       | market   |
|:------------|:---------|:--------------|:---------|
| R01         | North    | United States | Domestic |
| R02         | South    | United States | Domestic |

### Table `fact_sales`
```sql
CREATE TABLE fact_sales (
  sale_id BIGINT,
  date_id BIGINT,
  product_id VARCHAR,
  customer_id VARCHAR,
  region_id VARCHAR,
  quantity BIGINT,
  unit_price DOUBLE,
  cost DOUBLE,
  revenue DOUBLE
);
```
**Example Rows:**
|   sale_id |   date_id | product_id   | customer_id   | region_id   |   quantity |   unit_price |   cost |   revenue |
|----------:|----------:|:-------------|:--------------|:------------|-----------:|-------------:|-------:|----------:|
|         1 |  20230413 | P031         | C0188         | R04         |          4 |       360.1  | 199.58 |   1440.4  |
|         2 |  20240311 | P018         | C0111         | R04         |          1 |       186.22 | 134.15 |    186.22 |

## 3. Distinct Values for Categorical Columns
- `dim_region.region`: ['East', 'North', 'South', 'West']
- `dim_region.country`: ['United States']
- `dim_region.market`: ['Domestic']
- `dim_product.category`: ['Accessories', 'Computers', 'Displays', 'Networking', 'Storage']
- `dim_product.subcategory`: ['Audio', 'Desktops', 'Docking Stations', 'Keyboards', 'Laptops', 'Mice', 'Monitors', 'Networking', 'Peripherals', 'Storage']
- `dim_product.brand`: ['ComputeX', 'DigitalWorks', 'NeoSystems', 'NextGen', 'ProLine', 'TechCore', 'UltraGear', 'XTech']
- `dim_customer.age_group`: ['18-24', '25-34', '35-44', '45-54', '55+']
- `dim_customer.gender`: ['F', 'M']
- `dim_customer.customer_type`: ['Corporate', 'Retail']
- `dim_date.year`: [2023, 2024]
- `dim_date.quarter`: ['Q1', 'Q2', 'Q3', 'Q4']
- `dim_date.is_weekend`: [False, True]

## 4. DuckDB SQL Best Practices
- When comparing averages across segments (`Corporate` vs. `Retail`), always use `GROUP BY customer_type` or `AVG(CASE WHEN ... THEN val ELSE NULL END)`—never put `ELSE 0` inside `AVG()`, as `0` skews the denominator across all rows.
- For per-transaction metrics, use `AVG(...)` per row rather than `SUM(...)`, because customer segments have different transaction counts.
