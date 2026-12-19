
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

# 1. Class-wise metric comparison
x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(9, 6))
plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1_score, width, label="F1 Score")

plt.xticks(x, classes)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Class-wise Sentiment Classification Performance")
plt.legend()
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

# 3. Class distribution in test dataset
plt.figure(figsize=(8, 5))
plt.bar(classes, support)
plt.title("Sentiment Class Distribution in Test Dataset")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES, "test_sentiment_distribution.png"),
    dpi=300
)
plt.close()

print("\nAll performance analysis files generated successfully!")
print("Saved in:", FIGURES)
