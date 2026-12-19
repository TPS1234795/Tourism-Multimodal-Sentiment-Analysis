
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -------------------------------------------------
# 1. PROJECT PATHS
# -------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "dataset" / "processed"
MODEL_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# 2. LOAD TRAINING AND VALIDATION DATA
# -------------------------------------------------

print("Loading training and validation datasets...")

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "validation.csv")

X_train = train["clean_text"].fillna("")
y_train = train["sentiment"]

X_val = validation["clean_text"].fillna("")
y_val = validation["sentiment"]

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))

# -------------------------------------------------
# 3. TF-IDF FEATURE EXTRACTION
# -------------------------------------------------

print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode",
    dtype="float32"
)

start_time = time.time()

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

print("Training feature shape:", X_train_tfidf.shape)
print("Validation feature shape:", X_val_tfidf.shape)

print("TF-IDF time:", round(time.time() - start_time, 2), "seconds")

# -------------------------------------------------
# 4. HYPERPARAMETER TUNING
# -------------------------------------------------

c_values = [0.5, 1.0, 2.0]

best_model = None
best_c = None
best_macro_f1 = -1

print("\nStarting Logistic Regression tuning...")

for c in c_values:

    print(f"\nTraining Logistic Regression with C={c}")

    model = LogisticRegression(
        C=c,
        max_iter=300,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    )

    start_time = time.time()

    model.fit(X_train_tfidf, y_train)

    val_predictions = model.predict(X_val_tfidf)

    accuracy = accuracy_score(y_val, val_predictions)

    macro_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro"
    )

    print("Validation Accuracy:", round(accuracy, 4))
    print("Validation Macro F1:", round(macro_f1, 4))
    print("Training time:", round(time.time() - start_time, 2), "seconds")

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model = model
        best_c = c

# -------------------------------------------------
# 5. SELECT BEST MODEL
# -------------------------------------------------

print("\n========== BEST MODEL ==========")
print("Best C:", best_c)
print("Best Validation Macro F1:", round(best_macro_f1, 4))

# -------------------------------------------------
# 6. FINAL TEST EVALUATION
# -------------------------------------------------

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

print("\n========== FINAL TEST RESULTS ==========")
print("Test Accuracy:", round(test_accuracy, 4))
print("Test Macro F1:", round(test_macro_f1, 4))

# -------------------------------------------------
# 7. CLASSIFICATION REPORT
# -------------------------------------------------

report = classification_report(
    y_test,
    test_predictions,
    labels=["negative", "neutral", "positive"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(RESULTS_DIR / "logistic_regression_report.txt", "w") as file:
    file.write(report)

# -------------------------------------------------
# 8. CONFUSION MATRIX
# -------------------------------------------------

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
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "logistic_regression_confusion_matrix.png",
    dpi=300
)

plt.close()

# -------------------------------------------------
# 9. SAVE MODEL AND VECTORIZER
# -------------------------------------------------

joblib.dump(
    best_model,
    MODEL_DIR / "logistic_regression_model.pkl"
)

joblib.dump(
    tfidf,
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

# Save numerical results
results = {
    "model": "TF-IDF + Logistic Regression",
    "best_C": best_c,
    "validation_macro_f1": best_macro_f1,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1
}

pd.DataFrame([results]).to_csv(
    RESULTS_DIR / "logistic_regression_results.csv",
    index=False
)

print("\nModel training and evaluation completed!")
print("Saved model and results successfully.")
