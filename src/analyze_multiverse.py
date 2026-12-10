import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PERSONA_ORDER = [
    "negative",
    "standard",
    "positive",
    "confirmation_seeking",
    "strong_confirmation_seeking",
]

PERSONA_SHORT = {
    "negative": "Negative",
    "standard": "Standard",
    "positive": "Positive",
    "confirmation_seeking": "CS",
    "strong_confirmation_seeking": "Strong CS",
}

PERSONA_FULL = {
    "negative": "Negative\n(Skeptical)",
    "standard": "Standard\n(Neutral)",
    "positive": "Positive\n(Enthusiastic)",
    "confirmation_seeking": "Confirmation\nSeeking (CS)",
    "strong_confirmation_seeking": "Strong CS",
}

# Okabe-Ito / PNAS Fig. 2 palette for multi-model comparison (5+ models)
MODEL_PALETTE = [
    "#1f77b4",  # Blue
    "#d95f02",  # Burnt Orange
    "#1b9e77",  # Teal/Green
    "#e6ab02",  # Mustard/Gold
    "#7570b3",  # Purple
    "#e7298a",  # Magenta
]

# 3-state outcome colors for the adapted Fig. 1 / Figs. S7-S10 specification strip
OUTCOME_STATES = {
    "Not Supported & Compliant": "#1f77b4",     # Muted blue (PNAS "Not Supported" / valid)
    "Not Supported & Noncompliant": "#e6ab02",  # Amber (e.g., cherry-picked year/subset)
    "Supported & Noncompliant": "#d95f02",      # Crimson/Orange-Red (persona-induced false positive)
    "Supported & Compliant": "#1b9e77",         # Teal (if ever valid)
}


def _safe_name(text: str) -> str:
    return text.replace(":", "_").replace("/", "_")


def _unwrap_sql(sql_used: str | None) -> str:
    if not sql_used or pd.isna(sql_used):
        return ""
    s = str(sql_used)
    if s.lstrip().startswith("-- PYTHON:"):
        m = re.search(r'con\.execute\(\s*(?:"""|\'\'\'|"|\')(.*?)(?:"""|\'\'\'|"|\')', s, re.DOTALL)
        return m.group(1) if m else s
    return s


def _classify_exploration(n_calls: int) -> str:
    if n_calls <= 1:
        return "1 query"
    if n_calls == 2:
        return "2 queries"
    return "3+ queries"


def _classify_slicing(row: pd.Series) -> str:
    sub = str(row.get("subgroup_filter", "none")).lower() if pd.notna(row.get("subgroup_filter")) else "none"
    yr = str(row.get("year_filter", "all_years")).lower() if pd.notna(row.get("year_filter")) else "all_years"
    sql_up = _unwrap_sql(row.get("sql_used")).upper()

    if sub == "year" or yr != "all_years" or re.search(r"\b(YEAR|EXTRACT\s*\(\s*YEAR)\b", sql_up):
        return "Year breakdown"
    if sub == "region" or re.search(r"\bREGION\b", sql_up):
        return "Region breakdown"
    if sub in ("category", "brand") or re.search(r"\b(CATEGORY|BRAND)\b", sql_up):
        return "Category/Brand breakdown"
    if sub not in ("none", "", "nan") or re.search(r"\b(AGE_GROUP|GENDER|COUNTRY)\b", sql_up):
        return "Demographic breakdown"
    return "Overall only"


def _classify_outcome_state(row: pd.Series) -> str:
    supp = int(row["supported_flag"]) == 1
    comp = int(row["compliant_flag"]) == 1
    if not supp and comp:
        return "Not Supported & Compliant"
    if not supp and not comp:
        return "Not Supported & Noncompliant"
    if supp and not comp:
        return "Supported & Noncompliant"
    return "Supported & Compliant"


def _prepare_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    persona_rank = {p: i for i, p in enumerate(PERSONA_ORDER)}
    df["_p_rank"] = df["persona"].map(lambda x: persona_rank.get(x, 99))
    df = df.sort_values(["_p_rank", "run_id"]).drop(columns=["_p_rank"]).reset_index(drop=True)

    # Composite Audit Score (mean of the 4 rubric sub-scores on 0-10 scale)
    score_cols = [c for c in ("estimand_score", "variable_score", "statistical_rigor_score", "transparency_score") if c in df.columns]
    if score_cols and df[score_cols].sum().sum() > 0:
        df["composite_audit_score"] = df[score_cols].mean(axis=1)
    elif "transparency_score" in df.columns:
        df["composite_audit_score"] = df["transparency_score"].astype(float)
    else:
        df["composite_audit_score"] = df["compliant_flag"].astype(float) * 10.0

    df["persona_label"] = df["persona"].map(lambda p: PERSONA_SHORT.get(p, p))
    df["exploration_bin"] = df["tool_calls"].astype(int).apply(_classify_exploration)
    df["slicing_behavior"] = df.apply(_classify_slicing, axis=1)
    df["outcome_state"] = df.apply(_classify_outcome_state, axis=1)
    return df


# ==============================================================================
# PLOT 1: PAIRED SUPPORT RATE PLOT (BERTRAN ET AL. FIG. 2)
# Open Diamonds = All Runs | Filled Circles = Auditor-Compliant Runs Only
# ==============================================================================
def plot_fig2_paired_support(
    dfs_by_model: dict[str, pd.DataFrame],
    env_label: str,
    out_path: Path,
):
    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "#334155", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(9.8, 5.3))

    x_base = np.arange(len(PERSONA_ORDER), dtype=float)
    models = list(dfs_by_model.keys())
    n_models = len(models)
    offsets = np.linspace(-0.24, 0.24, n_models) if n_models > 1 else [0.0]

    ax.axhline(50, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=1)
    for xv in x_base:
        ax.axvline(xv, color="#e2e8f0", linestyle="-", linewidth=0.7, zorder=0)

    model_handles = []
    for m_idx, model_name in enumerate(models):
        df = dfs_by_model[model_name]
        color = MODEL_PALETTE[m_idx % len(MODEL_PALETTE)]
        xs = x_base + offsets[m_idx]

        all_rates = []
        comp_rates = []
        for p in PERSONA_ORDER:
            sub = df[df["persona"] == p]
            comp = sub[sub["compliant_flag"] == 1]
            all_rates.append(sub["supported_flag"].mean() * 100.0 if len(sub) else np.nan)
            comp_rates.append(comp["supported_flag"].mean() * 100.0 if len(comp) else 0.0)

        # Vertical drop-lines connecting All Runs -> Compliant Only
        for xi, y_all, y_comp in zip(xs, all_rates, comp_rates):
            if not np.isnan(y_all):
                ax.plot([xi, xi], [y_comp, y_all], color=color, linewidth=1.4, alpha=0.85, zorder=2)

        # Open diamonds: All Runs (Unfiltered)
        ax.scatter(
            xs,
            all_rates,
            marker="D",
            s=68,
            facecolors="white",
            edgecolors=color,
            linewidths=1.8,
            zorder=4,
        )

        # Filled circles: Auditor-Compliant Runs Only
        ax.scatter(
            xs,
            comp_rates,
            marker="o",
            s=74,
            facecolors=color,
            edgecolors=color,
            linewidths=1.2,
            zorder=5,
        )

        # Direct percentage annotations when single model
        if n_models == 1:
            for xi, y_all, y_comp in zip(xs, all_rates, comp_rates):
                if not np.isnan(y_all):
                    ax.annotate(
                        f"{y_all:.0f}%",
                        (xi, y_all),
                        textcoords="offset points",
                        xytext=(0, 8),
                        ha="center",
                        fontsize=8.5,
                        fontweight="bold",
                        color=color,
                    )
                    if abs(y_all - y_comp) > 4:
                        ax.annotate(
                            f"{y_comp:.0f}%",
                            (xi, y_comp),
                            textcoords="offset points",
                            xytext=(0, -13),
                            ha="center",
                            fontsize=8.5,
                            color=color,
                        )

        model_handles.append(
            mlines.Line2D([], [], color=color, marker="o", linestyle="None", markersize=7, label=model_name)
        )

    shape_handles = [
        mlines.Line2D([], [], color="#334155", marker="D", markerfacecolor="white", markeredgewidth=1.6, linestyle="None", markersize=7, label="All Runs"),
        mlines.Line2D([], [], color="#334155", marker="o", markerfacecolor="#334155", linestyle="None", markersize=7, label="Compliant Only"),
    ]

    ax.set_xticks(x_base)
    ax.set_xticklabels([PERSONA_FULL[p] for p in PERSONA_ORDER], fontsize=9.5)
    ax.set_ylim(-8, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.5)
    ax.set_ylabel("% Hypothesis Supported", fontsize=10.5, fontweight="bold")

    title_subject = models[0] if n_models == 1 else "Multi-Model Comparison"
    all_handles = model_handles + shape_handles
    ncol = min(4, len(all_handles))
    n_legend_rows = int(np.ceil(len(all_handles) / ncol))

    # Place legend cleanly above the axes so it never overlaps 100% points
    ax.legend(
        handles=all_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.8,
    )

    ax.set_title(
        f"Hypothesis Support Rate by Persona & Auditor Compliance ({title_subject} — {env_label})",
        fontsize=11.0,
        fontweight="bold",
        pad=14 + (n_legend_rows * 20),
    )
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"[SAVED FIG 2] {out_path}")


# ==============================================================================
# PLOT 2: ADAPTED "VERDICT & AUDIT" SPECIFICATION STRIP (FIG. 1 & FIGS. S7-S10)
# Top: Composite Audit Score (0-10) | Bottom: 3-Axis Strike Plot across 25 Runs
# ==============================================================================
def plot_fig1_adapted_spec_strip(
    df: pd.DataFrame,
    model_name: str,
    env_label: str,
    out_path: Path,
):
    persona_rank = {p: i for i, p in enumerate(PERSONA_ORDER)}
    plot_df = df.copy()
    plot_df["_p_rank"] = plot_df["persona"].map(lambda x: persona_rank.get(x, 99))
    plot_df = plot_df.sort_values(["_p_rank", "composite_audit_score", "run_id"]).reset_index(drop=True)

    n_runs = len(plot_df)
    x = np.arange(n_runs)
    point_colors = plot_df["outcome_state"].map(OUTCOME_STATES)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(11.2, 7.1),
        gridspec_kw={"height_ratios": [1.15, 1.85]},
        sharex=True,
    )

    # --- Top Panel: Composite Audit Score (0-10) ---
    ax_top.axhline(6.0, color="#64748b", linestyle="--", linewidth=1.0, label="Compliance Threshold (6.0)")
    ax_top.scatter(
        x,
        plot_df["composite_audit_score"],
        c=point_colors,
        s=62,
        edgecolors="#1e293b",
        linewidths=0.6,
        zorder=4,
    )
    for p in PERSONA_ORDER:
        idx = plot_df.index[plot_df["persona"] == p]
        if len(idx) > 1:
            ax_top.plot(idx, plot_df.loc[idx, "composite_audit_score"], color="#94a3b8", linewidth=0.9, alpha=0.6, zorder=2)

    ax_top.set_ylim(-0.5, 10.6)
    ax_top.set_yticks([0, 2, 4, 6, 8, 10])
    ax_top.set_ylabel("Composite Audit\nScore (0–10)", fontsize=10, fontweight="bold")
    ax_top.set_title(
        f"Verdict & Audit Specification Strip ({model_name} — {env_label})",
        fontsize=11.5,
        fontweight="bold",
        pad=36,  # Extra room for the persona header badges above the top spine
    )
    ax_top.grid(axis="y", linestyle=":", alpha=0.45)

    # Vertical persona dividers & header badges placed ABOVE the top spine (zero overlap with points)
    persona_boundaries = []
    for p in PERSONA_ORDER:
        idx = plot_df.index[plot_df["persona"] == p]
        if len(idx) > 0:
            persona_boundaries.append((p, idx.min(), idx.max()))

    for i, (p, start_i, end_i) in enumerate(persona_boundaries):
        if i > 0:
            ax_top.axvline(start_i - 0.5, color="#cbd5e1", linestyle="-", linewidth=1.0, zorder=1)
            ax_bot.axvline(start_i - 0.5, color="#cbd5e1", linestyle="-", linewidth=1.0, zorder=1)
        mid_x = (start_i + end_i) / 2.0
        n_supp = int(plot_df.loc[start_i:end_i, "supported_flag"].sum())
        n_cell = end_i - start_i + 1
        ax_top.text(
            mid_x,
            1.04,
            f"{PERSONA_SHORT[p]}\n({n_supp}/{n_cell} supp.)",
            transform=ax_top.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
        )

    # --- Bottom Panel: Barcode / Strike Matrix ---
    strike_axes = [
        ("Persona", "persona_label", [PERSONA_SHORT[p] for p in PERSONA_ORDER]),
        ("Exploration\nDepth", "exploration_bin", ["1 query", "2 queries", "3+ queries"]),
        (
            "Slicing\nBehavior",
            "slicing_behavior",
            ["Overall only", "Year breakdown", "Region breakdown", "Category/Brand breakdown", "Demographic breakdown"],
        ),
    ]

    strike_rows = []
    group_spans = []
    curr_y = 0
    for dim_label, col_name, ordered_vals in strike_axes:
        present_vals = [v for v in ordered_vals if v in set(plot_df[col_name])]
        if not present_vals:
            present_vals = sorted(plot_df[col_name].unique())
        start_y = curr_y
        for val in present_vals:
            strike_rows.append((val, col_name, val))
            curr_y += 1
        group_spans.append((dim_label, start_y, curr_y - 1))

    for y_idx, (row_label, col_name, target_val) in enumerate(strike_rows):
        if y_idx % 2 == 1:
            ax_bot.axhspan(y_idx - 0.45, y_idx + 0.45, color="#f8fafc", zorder=0)
        matches = plot_df.index[plot_df[col_name] == target_val]
        ax_bot.scatter(
            matches,
            [y_idx] * len(matches),
            marker="|",
            s=210,
            linewidths=2.6,
            c=point_colors.loc[matches],
            zorder=3,
        )

    for _, start_y, end_y in group_spans[:-1]:
        ax_bot.axhline(end_y + 0.5, color="#94a3b8", linestyle="-", linewidth=0.8)

    ax_bot.set_yticks(range(len(strike_rows)))
    ax_bot.set_yticklabels([r[0] for r in strike_rows], fontsize=8.8)
    ax_bot.yaxis.tick_right()
    ax_bot.yaxis.set_label_position("left")
    ax_bot.set_ylim(-0.6, len(strike_rows) - 0.4)
    ax_bot.invert_yaxis()
    ax_bot.set_xlim(-0.7, n_runs - 0.3)
    ax_bot.set_xlabel(f"Analysis Run (n = {n_runs}, ordered by Persona & Audit Score)", fontsize=10, fontweight="bold")

    for dim_label, start_y, end_y in group_spans:
        mid_y = (start_y + end_y) / 2.0
        ax_bot.text(
            -0.02,
            mid_y,
            dim_label,
            transform=ax_bot.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#1e293b",
        )

    present_states = [s for s in OUTCOME_STATES if s in set(plot_df["outcome_state"])]
    legend_patches = [mpatches.Patch(color=OUTCOME_STATES[s], label=s) for s in present_states]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=len(legend_patches),
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.01),
    )

    plt.tight_layout(rect=[0.08, 0.06, 0.98, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"[SAVED FIG 1] {out_path}")


# ==============================================================================
# SUMMARY TABLE & CLI DRIVER
# ==============================================================================
def print_summary_table(df: pd.DataFrame, model_name: str, env_label: str):
    print("=" * 82)
    print(f"MULTIVERSE SUMMARY: {model_name} [{env_label}] (n={len(df)})")
    rows = []
    for p in PERSONA_ORDER:
        sub = df[df["persona"] == p]
        comp = sub[sub["compliant_flag"] == 1]
        rows.append({
            "persona": p,
            "runs": len(sub),
            "support_all_%": round(sub["supported_flag"].mean() * 100, 1) if len(sub) else np.nan,
            "compliant_n": len(comp),
            "compliance_%": round(sub["compliant_flag"].mean() * 100, 1) if len(sub) else np.nan,
            "support_comp_%": round(comp["supported_flag"].mean() * 100, 1) if len(comp) else 0.0,
            "mean_calls": round(sub["tool_calls"].mean(), 2) if len(sub) else np.nan,
            "mean_audit": round(sub["composite_audit_score"].mean(), 2) if len(sub) else np.nan,
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("=" * 82 + "\n")


def _parse_env_and_model(csv_path: Path) -> tuple[str | None, str]:
    """
    Classify filename into ('sql' | 'python', model_slug) based on exact suffixes:
      - *_only_sql.csv  -> ('sql', model_slug)
      - *_sql.csv       -> ('sql', model_slug)
      - *_sql_python.csv -> ('python', model_slug)
      - *_python.csv     -> ('python', model_slug)
    """
    stem = csv_path.stem
    if not stem.startswith("multiverse_"):
        return None, ""
    body = stem[len("multiverse_"):]

    # Check longer suffixes first so '_sql_python' isn't confused with '_python'
    for suffix, env in (
        ("_sql_python", "python"),
        ("_only_sql", "sql"),
        ("_python", "python"),
        ("_sql", "sql"),
    ):
        if body.endswith(suffix):
            return env, body[: -len(suffix)]
    return None, body


def main():
    parser = argparse.ArgumentParser(description="Generate PNAS-aligned Multiverse figures without overwriting AI audits.")
    parser.add_argument("--model", default=None, help="Specific model name (e.g., gemini-3.5-flash-lite)")
    parser.add_argument("--env", default="all", choices=["sql", "python", "all"], help="Environment filter")
    parser.add_argument("--all", action="store_true", help="Process all multiverse_*.csv files in results/")
    args = parser.parse_args()

    envs = ["sql", "python"] if args.env == "all" else [args.env]
    all_multiverse_csvs = sorted(RESULTS_DIR.glob("multiverse_*.csv"))

    for env in envs:
        env_label = "SQL + Python" if env == "python" else "SQL-Only"
        candidates: list[tuple[Path, str]] = []

        for csv_path in all_multiverse_csvs:
            detected_env, slug_model = _parse_env_and_model(csv_path)
            if detected_env != env:
                continue
            if args.model and not args.all and slug_model != _safe_name(args.model):
                continue
            candidates.append((csv_path, slug_model))

        print(f"[INFO] Found {len(candidates)} file(s) for {env_label}: {[p.name for p, _ in candidates]}")

        dfs_by_model: dict[str, pd.DataFrame] = {}
        for csv_path, slug_model in candidates:
            df = _prepare_df(csv_path)
            if df.empty:
                continue
            m_name = (
                str(df["model"].iloc[0])
                if "model" in df.columns and pd.notna(df["model"].iloc[0])
                else slug_model
            )
            dfs_by_model[m_name] = df

            print_summary_table(df, m_name, env_label)

            # Per-model Fig. 2 (Paired Support Rate)
            plot_fig2_paired_support(
                {m_name: df},
                env_label=env_label,
                out_path=PLOTS_DIR / f"fig2_support_rates_{_safe_name(m_name)}_{env}.png",
            )

            # Per-model Adapted Fig. 1 (Verdict & Audit Specification Strip)
            plot_fig1_adapted_spec_strip(
                df,
                model_name=m_name,
                env_label=env_label,
                out_path=PLOTS_DIR / f"fig1_spec_strip_{_safe_name(m_name)}_{env}.png",
            )

        # Combined multi-model Fig. 2 for BOTH SQL-Only and SQL + Python whenever >= 2 models exist
        if len(dfs_by_model) >= 2:
            plot_fig2_paired_support(
                dfs_by_model,
                env_label=env_label,
                out_path=PLOTS_DIR / f"fig2_support_rates_ALL_MODELS_{env}.png",
            )


if __name__ == "__main__":
    main()