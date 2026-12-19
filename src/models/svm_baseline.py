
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

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "dataset" / "processed"
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
print("Loading datasets...")

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "validation.csv")

X_train = train["clean_text"].fillna("")
y_train = train["sentiment"]

X_val = validation["clean_text"].fillna("")
y_val = validation["sentiment"]

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))

# TF-IDF
print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode"
)

start = time.time()

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

print("Feature shape:", X_train_tfidf.shape)
print("TF-IDF time:", round(time.time() - start, 2))

# Hyperparameter tuning
c_values = [0.5, 1.0, 2.0]

best_model = None
best_c = None
best_f1 = -1

print("\nStarting Linear SVM tuning...")

for c in c_values:

    print(f"\nTraining Linear SVM with C={c}")

    model = LinearSVC(
        C=c,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )

    start = time.time()

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_val_tfidf)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print("Validation Accuracy:", round(accuracy, 4))
    print("Validation Macro F1:", round(macro_f1, 4))
    print("Training time:", round(time.time() - start, 2))

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_model = model
        best_c = c

print("\n========== BEST SVM MODEL ==========")
print("Best C:", best_c)
print("Best Validation Macro F1:", round(best_f1, 4))

# Final test evaluation
print("\nLoading test dataset...")

test = pd.read_csv(DATA / "test.csv")

X_test = test["clean_text"].fillna("")
y_test = test["sentiment"]

X_test_tfidf = tfidf.transform(X_test)

test_predictions = best_model.predict(X_test_tfidf)

test_accuracy = accuracy_score(y_test, test_predictions)

test_macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro"
)

print("\n========== FINAL SVM TEST RESULTS ==========")
print("Test Accuracy:", round(test_accuracy, 4))
print("Test Macro F1:", round(test_macro_f1, 4))

# Classification report
report = classification_report(
    y_test,
    test_predictions,
    labels=["negative", "neutral", "positive"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(RESULTS_DIR / "svm_classification_report.txt", "w") as file:
    file.write(report)

# Confusion matrix
labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(cmap="Blues", values_format="d")
plt.title("Linear SVM - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "svm_confusion_matrix.png",
    dpi=300
)

plt.close()

# Save model and vectorizer
joblib.dump(
    best_model,
    MODEL_DIR / "linear_svm_model.pkl"
)

joblib.dump(
    tfidf,
    MODEL_DIR / "svm_tfidf_vectorizer.pkl"
)

# Save numerical results
pd.DataFrame([{
    "model": "TF-IDF + Linear SVM",
    "best_C": best_c,
    "validation_macro_f1": best_f1,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1
}]).to_csv(
    RESULTS_DIR / "svm_results.csv",
    index=False
)

print("\nLinear SVM training completed!")
print("Model and results saved successfully.")
