
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")

os.makedirs(FIGURES, exist_ok=True)

# Final multimodal model test results
classes = ["Negative", "Neutral", "Positive"]

precision = [0.83, 0.45, 0.86]
recall = [0.78, 0.39, 0.92]
f1_score = [0.81, 0.41, 0.89]
support = [1165, 628, 2376]

# Save class-wise performance table
df = pd.DataFrame({
    "Sentiment": classes,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1_score,
    "Support": support
})

df.to_csv(
    os.path.join(RESULTS, "class_wise_performance.csv"),
    index=False
)

print("\nCLASS-WISE PERFORMANCE")
print(df.to_string(index=False))

# 1. Class-wise metric comparison with exact values
x = np.arange(len(classes))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(x - width, precision, width, label="Precision")
bars2 = ax.bar(x, recall, width, label="Recall")
bars3 = ax.bar(x + width, f1_score, width, label="F1 Score")

# Add exact numerical values above bars
ax.bar_label(bars1, fmt="%.2f", padding=4, fontsize=10, fontweight="bold")
ax.bar_label(bars2, fmt="%.2f", padding=4, fontsize=10, fontweight="bold")
ax.bar_label(bars3, fmt="%.2f", padding=4, fontsize=10, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score")
ax.set_title("Class-wise Sentiment Classification Performance")
ax.legend()

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES, "class_wise_performance.png"),
    dpi=300
)
plt.close()

# 2. Confusion matrix
cm = np.array([
    [914, 150, 101],
    [145, 242, 241],
    [45, 150, 2181]
])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("Final Multimodal Model - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES, "final_confusion_matrix.png"),
    dpi=300
)
plt.close()

# 3. Class distribution in test dataset with exact values
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(classes, support)

# Add exact review counts above bars
ax.bar_label(
    bars,
    labels=[f"{value:,}" for value in support],
    padding=5,
    fontsize=12,
    fontweight="bold"
)

ax.set_ylim(0, max(support) * 1.15)
ax.set_title("Sentiment Class Distribution in Test Dataset")
ax.set_xlabel("Sentiment")
ax.set_ylabel("Number of Reviews")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES, "test_sentiment_distribution.png"),
    dpi=300
)
plt.close()

print("\nAll performance analysis files generated successfully!")
print("Saved in:", FIGURES)
