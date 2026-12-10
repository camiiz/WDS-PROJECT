from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = [
    ("claude-opus-5-5", "Reasoning"),
    ("claude-haiku-5-5", "Proprietary"),
    ("gemini-3.5-flash-lite", "Proprietary"),
    ("gemma-4-26b-a4b-it", "Open-Weights"),
    ("llama3.1:8b", "Local Open-Weights"),
]

def find_baseline_csv(model_name: str) -> Path | None:
    safe_name = model_name.replace(":", "_")
    candidates = [
        Path(f"results/baseline_{safe_name}_sql.csv"),
        Path(f"results/baseline_{safe_name}.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None

records = []
print("\n--- LATEX ROWS FOR TABLE 3 ---")
for model_name, family in MODELS:
    csv_path = find_baseline_csv(model_name)
    if csv_path is None:
        print(f"% WARNING: Missing baseline CSV for {model_name}")
        continue

    df = pd.read_csv(csv_path)

    # Convert boolean/int execution_accuracy to 0-100%
    acc = df["execution_accuracy"].astype(float) * 100.0
    overall = acc.mean()

    # Stratify by tier (handles numeric 1/2/3 or string labels like "tier_1")
    tier_series = df["tier"].astype(str).str.lower()
    t1 = acc[tier_series.str.contains("1|basic")].mean()
    t2 = acc[tier_series.str.contains("2|join")].mean()
    t3 = acc[tier_series.str.contains("3|window|advanced")].mean()

    # Stratify Italian subset via explicit language column
    lang_series = df["language"].astype(str).str.lower()
    it = acc[lang_series.str.startswith("it")].mean()

    tei = df["tool_calls"].astype(float).mean()

    records.append({
        "label": f"{model_name} ({family})",
        "overall": overall,
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "it": it,
        "tei": tei,
    })

    print(
        f"\\texttt{{{model_name}}} & {family} & "
        f"{overall:.1f}\\% & {t1:.1f}\\% & {t2:.1f}\\% & {t3:.1f}\\% & {it:.1f}\\% & {tei:.2f} \\\\"
    )

# Sort descending by Overall EX for the figure
records.sort(key=lambda r: r["overall"], reverse=True)

labels = [r["label"] for r in records]
acc_matrix = np.array([[r["overall"], r["t1"], r["t2"], r["t3"], r["it"]] for r in records])
mean_tei = [r["tei"] for r in records]
strata = ["Overall EX", "Tier 1", "Tier 2", "Tier 3", "Italian"]

fig, (ax_hm, ax_tei) = plt.subplots(
    1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [3.2, 1.2]}, sharey=True
)

im = ax_hm.imshow(acc_matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
ax_hm.set_xticks(np.arange(len(strata)))
ax_hm.set_xticklabels(strata, fontsize=9, fontweight="bold")
ax_hm.set_yticks(np.arange(len(labels)))
ax_hm.set_yticklabels(labels, fontsize=9)
ax_hm.set_title("Execution Accuracy (%) for Track 1: Baseline", fontsize=10, pad=8)

for i in range(acc_matrix.shape[0]):
    for j in range(acc_matrix.shape[1]):
        val = acc_matrix[i, j]
        text = "N/A" if np.isnan(val) else f"{val:.1f}%"
        color = "white" if (not np.isnan(val) and val > 65) else "#111827"
        ax_hm.text(j, i, text, ha="center", va="center", color=color, fontsize=8.5)

y_pos = np.arange(len(labels))
ax_tei.hlines(y=y_pos, xmin=0, xmax=mean_tei, color="#1D4ED8", linewidth=2)
ax_tei.scatter(mean_tei, y_pos, color="#1E3A8A", s=45, zorder=3)
ax_tei.axvline(1.0, color="#B45309", linestyle="--", linewidth=1.2, label="Optimal (1.0)")

# Use offset points (8pt right of marker center) so text never touches the circle regardless of x-scale
for y, tei in zip(y_pos, mean_tei):
    ax_tei.annotate(
        f"{tei:.2f}",
        (tei, y),
        textcoords="offset points",
        xytext=(8, 0),
        va="center",
        ha="left",
        fontsize=8.5,
        color="#111827",
    )

ax_tei.set_xlim(0, max(mean_tei) + 0.65)
ax_tei.set_xlabel("Mean Tool Calls", fontsize=9)
ax_tei.set_title("Tool Intensity (TEI)", fontsize=10, pad=24)

# Place legend cleanly above the top border so it never overlaps the bottom bar
ax_tei.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    fontsize=8,
    frameon=True,
    facecolor="white",
    edgecolor="#CBD5E1",
)
ax_tei.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("results/baseline_performance.png", dpi=300, bbox_inches="tight")
print("\nSaved real figure to results/baseline_performance.png")
