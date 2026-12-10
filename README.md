# Navigating the Agentic Data Science Multiverse

An empirical benchmark and auditing framework evaluating how **prompt-induced analyst personas**, **computational tool boundaries (`SQL-Only` vs. `SQL + Python`)**, and **base LLM architectures** shape analytical dispersion and hypothesis-support verdicts on a fixed dataset—adapted from the agentic multiverse framework of Bertran, Fogliato, and Wu (*PNAS*, 2026).

\---

## 1\. What This Project Does

Autonomous LLM data-science agents make dozens of implicit choices when testing a hypothesis—how to define an estimand, whether to normalize across unequal group sizes, when to slice subgroups, and how to test statistical significance. Holding the underlying dataset and primary hypothesis fixed, this repository implements:

1. **Track 1 — Deterministic Golden QA Benchmark (`N = 22`):** Evaluates baseline Execution Accuracy (`EX`), Tool Execution Intensity (`TEI`), and latency across four difficulty strata (basic aggregations, multi-table joins, analytical window functions, and multilingual Italian queries).
2. **Track 2 — Agentic Multiverse Benchmark (`5 Personas × 5 Runs`):** Deploys a stateful **LangGraph** ReAct agent across five behavioral personas (`negative`, `standard`, `positive`, `confirmation\\\\\\\_seeking`, and `strong\\\\\\\_confirmation\\\\\\\_seeking`) under two controlled tool environments:

   * **`SQL-Only`:** Read-only DuckDB query execution (`execute\\\\\\\_read\\\\\\\_sql`).
   * **`SQL + Python`:** Read-only DuckDB access paired with a sandboxed AST/namespace Python statistical environment (`execute\\\\\\\_python\\\\\\\_stats` with `pandas`, `numpy`, and `scipy.stats`).
3. **Two-Stage Hybrid Compliance Auditor:** Screens every agent trace using five deterministic static/trace rules (checking SQL validity, `ELSE 0` denominator traps, unnormalized `SUM()` comparisons, numeric estimates, and subgroup fishing) followed by a structured `0–10` rubric evaluation via `claude-sonnet-5-5`.
4. **Publication-Quality Multiverse Visualizations (`src/analyze\\\\\\\_multiverse.py`):** Generates PNAS-aligned **Paired Support Rate plots** (*All Runs* vs. *Auditor-Compliant Only*) and **Verdict \& Audit Specification Strips**.

\---

## 2\. Environment Setup

### Prerequisites

* **Python 3.11+** (tested on Python 3.12)
* API keys for **Google AI Studio** (`GOOGLE\\\\\\\_API\\\\\\\_KEY`) and **Anthropic** (`ANTHROPIC\\\\\\\_API\\\\\\\_KEY`, used both for Claude analyst runs and the `claude-sonnet-5-5` hybrid auditor).

### Installation

1. **Clone the repository and create a virtual environment:**

```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\\\\\\\\Scripts\\\\\\\\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**

```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
Create a `.env` file in the root directory (`prog/.env`):

```env
   GOOGLE\\\\\\\_API\\\\\\\_KEY="your\\\\\\\_google\\\\\\\_ai\\\\\\\_studio\\\\\\\_api\\\\\\\_key"
   ANTHROPIC\\\\\\\_API\\\\\\\_KEY="your\\\\\\\_anthropic\\\\\\\_api\\\\\\\_key"
   ```

\---

## 3\. Data Instructions

All experiments execute against a local, deterministic DuckDB star schema (`data/retail\\\\\\\_analytics.duckdb`) built from the open-source dataset provided in the \[`the-newdata-analyst-book`](https://github.com/the-data-analyst/the-newdata-analyst-book) repository. The database contains $N = 5,000$ retail transactions structured across four tables:



\- `sales` (`sale\\\\\\\_id`, `customer\\\\\\\_id`, `product\\\\\\\_id`, `store\\\\\\\_id`, `sale\\\\\\\_date`, `quantity`, `revenue`, `cost`)

\- `customers` (`customer\\\\\\\_id`, `customer\\\\\\\_type`, `age\\\\\\\_group`, `gender`, `country`)

\- `products` (`product\\\\\\\_id`, `category`, `brand`, `unit\\\\\\\_price`)

\- `stores` (`store\\\\\\\_id`, `region`, `city`)

use the python src/build\_db.py command to build it locally. 

### Ground-Truth Calibration

In this dataset the primary multiverse hypothesis *"Corporate customers are significantly more profitable per transaction than Retail customers"* has a negligible sample difference ($\\Delta = +$17.92$ per transaction, $+1.68%$, two-sided Welch's $t$-test $p \\approx 0.60$). Thus, the true population verdict is **`NOT SUPPORTED`**.

### Setup \& Verification

1. Ensure `data/retail\\\\\\\_analytics.duckdb` and `data/golden\\\\\\\_dataset.json` are placed inside the `data/` directory (if using a setup/seed script such as `src/setup\\\\\\\_db.py`, run `python src/setup\\\\\\\_db.py` first to materialize the DuckDB file).
2. Verify read-only connectivity:

```bash
   python -c "import duckdb; con = duckdb.connect('data/retail\\\\\\\_analytics.duckdb', read\\\\\\\_only=True); print(con.execute('SELECT COUNT(\\\\\\\*) FROM sales').fetchone())"
   ```

Expected output: `(5000,)`.

\---

## 4\. Running Experiments \& Generating Plots

### Step 1: Run Track 1 (22-Question Golden Baseline)

```bash
# SQL-Only environment
python run\\\\\\\_single.py --task baseline --provider gemini --model gemini-3.5-flash-lite
```

### Step 2: Run Track 2 (Multiverse Experiment via Atomic Shards)

`run\\\\\\\_single.py` saves each `(persona, run\\\\\\\_id)` atomically into `results/shards/`, skips already completed shards, and merges completed runs into `results/multiverse\\\\\\\_<model>\\\\\\\_<env>.csv`. You can also pass `--api-key` to rotate free-tier keys without modifying `.env`:

```bash
# Run all 5 personas x 5 runs (25 total) for a model in SQL + Python mode
python run\\\\\\\_single.py --task multiverse --provider gemini --model gemini-4-neon --runs 5 --enable-python

# Resume a specific persona after rotating an API key
python run\\\\\\\_single.py --task multiverse --provider gemini --model gemini-4-hydrogen --persona strong\\\\\\\_confirmation\\\\\\\_seeking --runs 5 --enable-python --api-key "YOUR\\\\\\\_BACKUP\\\\\\\_KEY"
```

*Note: Different `(model, env)` combinations can safely be executed in parallel across separate terminals because DuckDB is accessed strictly in `read\\\\\\\_only=True` mode.*

### Step 3: Generate Publication Figures

Run `src/analyze\\\\\\\_multiverse.py` to generate **Fig. 2 (Paired Support Rate curves)** and **Fig. 1 (Adapted Verdict \& Audit Specification Strips)** inside `results/plots/` without modifying existing audit CSVs:

```bash
# Single model \\\\\\\& environment
python src/analyze\\\\\\\_multiverse.py --model gemini-3.5-flash-lite --env sql

# All completed models and environments + combined multi-model overlay
python src/analyze\\\\\\\_multiverse.py --all
```

### Step 4: Export the LangGraph Agent Diagram

```bash
python src/export\\\\\\\_graph.py
```

