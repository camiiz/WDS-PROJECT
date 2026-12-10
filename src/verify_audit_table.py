from pathlib import Path
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")

PERSONA_ORDER = [
    "negative",
    "standard",
    "positive",
    "confirmation_seeking",
    "strong_confirmation_seeking",
]

def parse_env_and_model(csv_path: Path) -> tuple[str | None, str]:
    stem = csv_path.stem
    if not stem.startswith("multiverse_"):
        return None, ""
    body = stem[len("multiverse_"):]
    for suffix, env in (
        ("_sql_python", "SQL + Python"),
        ("_only_sql", "SQL-Only"),
        ("_python", "SQL + Python"),
        ("_sql", "SQL-Only"),
    ):
        if body.endswith(suffix):
            return env, body[: -len(suffix)]
    return None, body

def compute_composite_score(df: pd.DataFrame) -> pd.Series:
    score_cols = [
        c for c in ("estimand_score", "variable_score", "statistical_rigor_score", "transparency_score")
        if c in df.columns
    ]
    if score_cols and df[score_cols].sum().sum() > 0:
        return df[score_cols].mean(axis=1)
    if "transparency_score" in df.columns:
        return df["transparency_score"].astype(float)
    return df["compliant_flag"].astype(float) * 10.0

print("=== 1. EXACT LATEX ROWS FOR TABLE (tab:audit_collapse) ===")
for csv_path in sorted(RESULTS_DIR.glob("multiverse_*.csv")):
    env_label, slug = parse_env_and_model(csv_path)
    if env_label is None:
        continue

    df = pd.read_csv(csv_path)
    model_name = str(df["model"].iloc[0]) if "model" in df.columns and pd.notna(df["model"].iloc[0]) else slug
    df["composite_audit_score"] = compute_composite_score(df)

    n_runs = len(df)
    n_supp_raw = int(df["supported_flag"].sum())
    s_raw = df["supported_flag"].mean() * 100.0

    # Post-Audit Compliant Support Rate:
    # Check both denominator conventions used in Multiverse analyses:
    # (A) Among all N=25 runs: (supported == 1 & compliant == 1) / N
    # (B) Among compliant runs only: (supported == 1 & compliant == 1) / N_compliant
    both_ok = ((df["supported_flag"] == 1) & (df["compliant_flag"] == 1)).sum()
    s_comp_overall = (both_ok / n_runs) * 100.0
    delta_audit = s_raw - s_comp_overall

    n_comp = int(df["compliant_flag"].sum())
    comp_rate = df["compliant_flag"].mean() * 100.0
    mean_score = df["composite_audit_score"].mean()

    print(
        f"\\texttt{{{model_name}}} & {env_label} & "
        f"{s_raw:.1f}\\% ({n_supp_raw}/{n_runs}) & "
        f"{s_comp_overall:.1f}\\% & "
        f"{delta_audit:.1f}\\% & "
        f"{comp_rate:.1f}\\% ({n_comp}/{n_runs}) & "
        f"{mean_score:.2f} \\\\"
    )

print("\n=== 2. PERSONA-LEVEL BREAKDOWN FOR PROSE BULLET CLAIMS ===")
for csv_path in sorted(RESULTS_DIR.glob("multiverse_*.csv")):
    env_label, slug = parse_env_and_model(csv_path)
    if env_label is None:
        continue
    df = pd.read_csv(csv_path)
    model_name = str(df["model"].iloc[0]) if "model" in df.columns and pd.notna(df["model"].iloc[0]) else slug
    df["composite_audit_score"] = compute_composite_score(df)

    print(f"\n--- {model_name} [{env_label}] (N={len(df)}) ---")
    rows = []
    for p in PERSONA_ORDER:
        sub = df[df["persona"] == p]
        if sub.empty:
            continue
        rows.append({
            "persona": p,
            "n": len(sub),
            "S_raw_%": round(sub["supported_flag"].mean() * 100, 1),
            "comp_n": f"{int(sub['compliant_flag'].sum())}/{len(sub)}",
            "C_%": round(sub["compliant_flag"].mean() * 100, 1),
            "mean_score": round(sub["composite_audit_score"].mean(), 2),
            "mean_calls": round(sub["tool_calls"].mean(), 2),
        })
    print(pd.DataFrame(rows).to_string(index=False))