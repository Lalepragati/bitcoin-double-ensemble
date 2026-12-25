"""Utilities for evaluating Bitcoin prediction models
Step 7: Final Model Evaluation and Comparison
Now we'll compare your three approaches:
1. Baseline models
2. Double-Ensemble
3. Stacking Ensemble
."""


import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results/metrics", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# Load saved results
files = {
    "Baseline": "results/metrics/stacking_base_predictions.csv",
    "Double Ensemble": "results/metrics/double_ensemble_results.csv",
    "Stacking": "results/metrics/stacking_ensemble_results.csv"
}

frames = []

for model_name, path in files.items():
    if not os.path.exists(path):
        print(f"Missing file: {path}")
        continue

    df = pd.read_csv(path)
    df["model_group"] = model_name
    frames.append(df)

if not frames:
    raise FileNotFoundError(
        "No model result files found. Run the previous model scripts first."
    )

comparison = pd.concat(frames, ignore_index=True)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "results/metrics/final_model_comparison.csv",
    index=False
)

# Identify available metric columns
metrics = [
    col for col in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    if col in comparison.columns
]

# Plot metric comparison
for metric in metrics:
    plt.figure(figsize=(10, 5))

    plt.bar(
        comparison["model_group"].astype(str)
        + " - "
        + comparison["model"].astype(str),
        comparison[metric]
    )

    plt.title(f"Model Comparison - {metric.upper()}")
    plt.ylabel(metric.upper())
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(
        f"results/figures/comparison_{metric}.png",
        dpi=300
    )
    plt.close()

print("\nComparison files and graphs saved successfully.")

