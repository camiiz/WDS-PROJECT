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

rows = []
for model_name, family in MODELS:
    csv_path = Path(f"results/baseline_{model_name.replace(':', '_')}_sql.csv")
    if not csv_path.exists():
        print(f"Missing: {csv_path}")
        continue
    df = pd.read_csv(csv_path)

    # Adjust column names below if your baseline CSV uses slightly different headers
    overall = df["is_correct"].mean() * 100
    t1 = df[df["tier"] == 1]["is_correct"].mean() * 100
    t2 = df[df["tier"] == 2]["is_correct"].mean() * 100
    t3 = df[df["tier"] == 3]["is_correct"].mean() * 100
    it = df[df["language"] == "it"]["is_correct"].mean() * 100
    tei = df["tool_calls"].mean()

    rows.append((f"{model_name} ({family})", overall, t1, t2, t3, it, tei))
    print(f"\\texttt{{{model_name}}} & {family} & {overall:.1f}\\% & {t1:.1f}\\% & {t2:.1f}\\% & {t3:.1f}\\% & {it:.1f}\\% & {tei:.2f} \\\\")