
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

# Results from the same multimodal test dataset
data = {
    "Model": [
        "Text-only SVM",
        "Image-only SVM",
        "Initial Multimodal",
        "Optimized Multimodal"
    ],
    "Accuracy": [
        0.811466,
        0.563444,
        0.807628,
        0.8004
    ],
    "Macro F1": [
        0.710414,
        0.285302,
        0.703310,
        0.7032
    ]
}

df = pd.DataFrame(data)

# Save comparison table
csv_path = os.path.join(RESULTS_DIR, "final_model_comparison.csv")
df.to_csv(csv_path, index=False)

print("\n========== FINAL MODEL COMPARISON ==========")
print(df.to_string(index=False))

# 1. Accuracy comparison
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(df["Model"], df["Accuracy"])

ax.set_title("Model Accuracy Comparison")
ax.set_ylabel("Test Accuracy")
ax.set_xlabel("Models")
ax.set_ylim(0, 0.95)
ax.set_xticks(range(len(df)))
ax.set_xticklabels(df["Model"], rotation=15, ha="right")

ax.bar_label(
    bars,
    labels=[f"{value:.2%}" for value in df["Accuracy"]],
    padding=5,
    fontsize=10,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "accuracy_comparison.png"),
    dpi=300
)
plt.close()

# 2. Macro F1 comparison
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(df["Model"], df["Macro F1"])

ax.set_title("Macro F1-Score Comparison")
ax.set_ylabel("Macro F1-Score")
ax.set_xlabel("Models")
ax.set_ylim(0, 0.85)
ax.set_xticks(range(len(df)))
ax.set_xticklabels(df["Model"], rotation=15, ha="right")

ax.bar_label(
    bars,
    labels=[f"{value:.2%}" for value in df["Macro F1"]],
    padding=5,
    fontsize=10,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "macro_f1_comparison.png"),
    dpi=300
)
plt.close()

# 3. Combined Accuracy and Macro F1 comparison
x = np.arange(len(df))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    df["Accuracy"],
    width,
    label="Accuracy"
)

bars2 = ax.bar(
    x + width / 2,
    df["Macro F1"],
    width,
    label="Macro F1"
)

# Add exact values above Accuracy bars
ax.bar_label(
    bars1,
    labels=[f"{value:.2%}" for value in df["Accuracy"]],
    padding=4,
    fontsize=9,
    fontweight="bold"
)

# Add exact values above Macro F1 bars
ax.bar_label(
    bars2,
    labels=[f"{value:.2%}" for value in df["Macro F1"]],
    padding=4,
    fontsize=9,
    fontweight="bold"
)

ax.set_xticks(x)
ax.set_xticklabels(df["Model"], rotation=15, ha="right")
ax.set_ylabel("Score")
ax.set_title("Accuracy and Macro F1 Comparison")
ax.set_ylim(0, 0.95)
ax.legend()

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "combined_model_comparison.png"),
    dpi=300
)
plt.close()

print("\nGraphs saved in:", FIGURES_DIR)
print("Comparison table saved in:", csv_path)
print("\nModel comparison completed successfully!")
