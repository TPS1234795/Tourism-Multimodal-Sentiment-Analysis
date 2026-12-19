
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

# Accuracy comparison
plt.figure(figsize=(10, 6))
bars = plt.bar(df["Model"], df["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Test Accuracy")
plt.xlabel("Models")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")

for bar, value in zip(bars, df["Accuracy"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.015,
        f"{value:.2%}",
        ha="center"
    )

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "accuracy_comparison.png"),
    dpi=300
)
plt.close()

# Macro F1 comparison
plt.figure(figsize=(10, 6))
bars = plt.bar(df["Model"], df["Macro F1"])
plt.title("Macro F1-Score Comparison")
plt.ylabel("Macro F1-Score")
plt.xlabel("Models")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")

for bar, value in zip(bars, df["Macro F1"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.015,
        f"{value:.2%}",
        ha="center"
    )

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "macro_f1_comparison.png"),
    dpi=300
)
plt.close()

# Combined comparison chart
x = np.arange(len(df))
width = 0.35

plt.figure(figsize=(11, 6))
plt.bar(x - width / 2, df["Accuracy"], width, label="Accuracy")
plt.bar(x + width / 2, df["Macro F1"], width, label="Macro F1")

plt.xticks(x, df["Model"], rotation=15, ha="right")
plt.ylabel("Score")
plt.title("Accuracy and Macro F1 Comparison")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "combined_model_comparison.png"),
    dpi=300
)
plt.close()

print("\nGraphs saved in:", FIGURES_DIR)
print("Comparison table saved in:", csv_path)
print("\nModel comparison completed successfully!")
