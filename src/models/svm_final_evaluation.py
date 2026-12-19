
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "dataset" / "processed"
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading datasets...")

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "validation.csv")
test = pd.read_csv(DATA / "test.csv")

X_train = train["clean_text"].fillna("")
y_train = train["sentiment"]

X_val = validation["clean_text"].fillna("")
y_val = validation["sentiment"]

X_test = test["clean_text"].fillna("")
y_test = test["sentiment"]

# Fit TF-IDF only on training data
print("\nFitting TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

# Selected configuration from validation
print("\nTraining selected Linear SVM...")

class_weights = {
    "negative": 1.0,
    "neutral": 4.0,
    "positive": 1.0
}

model = LinearSVC(
    C=0.25,
    class_weight=class_weights,
    max_iter=3000,
    random_state=42
)

start = time.time()
model.fit(X_train_tfidf, y_train)

print("Training time:", round(time.time() - start, 2))

# Validation evaluation for record
val_predictions = model.predict(X_val_tfidf)

print("\nValidation Macro F1:",
      round(f1_score(y_val, val_predictions, average="macro"), 4))

# Final test evaluation
print("\nEvaluating untouched test set...")

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n========== FINAL TEST RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

# Classification report
report = classification_report(
    y_test,
    predictions,
    labels=["negative", "neutral", "positive"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(RESULTS_DIR / "svm_final_classification_report.txt", "w") as f:
    f.write(report)

# Confusion matrix
labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Optimized Linear SVM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "svm_final_confusion_matrix.png",
    dpi=300
)

plt.close()

# Save model and vectorizer
joblib.dump(
    model,
    MODEL_DIR / "optimized_linear_svm.pkl"
)

joblib.dump(
    tfidf,
    MODEL_DIR / "optimized_svm_tfidf.pkl"
)

# Save metrics
pd.DataFrame([{
    "model": "Optimized TF-IDF + Linear SVM",
    "C": 0.25,
    "neutral_weight": 4.0,
    "test_accuracy": accuracy,
    "test_macro_f1": macro_f1
}]).to_csv(
    RESULTS_DIR / "optimized_svm_test_results.csv",
    index=False
)

print("\nFinal model saved successfully!")
